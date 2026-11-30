"""Thin behaviour layer: zones, dwell / loiter, approaching, entry, exit, track loss and re-acquisition.

Input: the per-track dicts from ``Pipeline.objects()`` (or ``Tracker.outputs()``), one call per time step.
Output: timestamped events with the track id, a plain-language reason and the measurements behind it.

What this layer does NOT do: risk scores, priorities, recommendations ("call the police"). Those depend on the
site and its rules and belong in the operator application. This layer only states what the track did, with the
uncertainty taken into account, so the application can decide what it means.

Uncertainty
    A 3D track has a position uncertainty (``pos_sigma_m``). Zone membership is a probability: the signed distance
    to the zone edge divided by that sigma. "entered" needs P(inside) >= 0.9 held for 1.5 s, "left" needs
    P(inside) <= 0.1 held for 1.5 s, so a track hovering on the boundary does not flicker in and out.
    "approaching" needs a closing speed above its own noise, an arrival within 30 s at that speed, and a heading
    mostly at the zone (closing speed >= 0.6 x ground speed), so a drone circling the zone is reported as
    loitering, not as approaching every time it turns toward it. A one-camera track has no range; it can only be
    tested against image zones (a polygon in that camera's pixels).

Identity gaps
    The tracker forgets a track that has been unseen for its ID memory (15 s by default). If a new track appears
    later where the old one could have flown in the meantime (max speed x gap + both uncertainties), this layer
    links it ("reacquired") and carries the dwell time over. The link is a hypothesis and the event says so.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import erf, sqrt

import numpy as np

__all__ = ['WorldZone', 'ImageZone', 'BehaviourConfig', 'BehaviourMonitor']

_ALARM_LEVELS = ('WATCH', 'possible_drone', 'DRONE', 'DRONE_single')


def _phi(x: float) -> float:
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def _signed_distance(poly: np.ndarray, p: np.ndarray) -> float:
    """Distance from point p to the polygon edge; positive inside, negative outside."""
    a = poly; b = np.roll(poly, -1, axis=0)
    ab = b - a; ap = p - a
    t = np.clip(np.einsum('ij,ij->i', ap, ab) / np.maximum(np.einsum('ij,ij->i', ab, ab), 1e-12), 0.0, 1.0)
    d = float(np.min(np.linalg.norm(a + t[:, None] * ab - p, axis=1)))
    # even-odd rule for inside
    x, y = p; inside = False
    for (x1, y1), (x2, y2) in zip(a, b):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return d if inside else -d


@dataclass
class WorldZone:
    """A zone on the site map: polygon in world x/y (metres), optional height band (above ground)."""
    name: str
    polygon: list
    max_altitude_m: float | None = None
    near_m: float = 50.0          # "near the zone" for loiter and approach
    kind: str = 'restricted'      # restricted | asset | warning | ignore: descriptive only (drawing, filtering)
    min_altitude_m: float = 0.0   # bottom of the zone above ground (drawing only)
    loiter_s: float | None = None  # dwell time that counts as loitering here (None = BehaviourConfig.loiter_s)

    def __post_init__(self):
        self._poly = np.asarray(self.polygon, float)
        if self._poly.ndim != 2 or self._poly.shape[0] < 3 or self._poly.shape[1] != 2:
            raise ValueError(f'zone {self.name!r}: polygon needs at least 3 (x, y) points')


@dataclass
class ImageZone:
    """A zone in one camera's image (pixels), for tracks seen by a single camera (no range)."""
    name: str
    camera: int | str
    polygon: list
    pixel_sigma: float = 4.0

    def __post_init__(self):
        self._poly = np.asarray(self.polygon, float)
        if self._poly.ndim != 2 or self._poly.shape[0] < 3 or self._poly.shape[1] != 2:
            raise ValueError(f'zone {self.name!r}: polygon needs at least 3 (u, v) points')


@dataclass
class BehaviourConfig:
    p_enter: float = 0.9          # P(inside) to report "entered"
    p_exit: float = 0.1           # P(inside) to report "left"
    confirm_s: float = 1.5        # ...held this long (debounces noisy positions on the boundary)
    loiter_s: float = 60.0        # time near a zone (or within loiter_radius_m anywhere) to report "loitering"
    loiter_radius_m: float = 40.0
    approach_window_s: float = 5.0
    approach_min_mps: float = 1.0  # closing speed to report "approaching"
    approach_sigmas: float = 2.0   # ...and it must exceed this many sigmas of its own noise
    approach_eta_s: float = 30.0   # ...and reach the edge within this time at that speed (not just drifting closer)
    approach_heading: float = 0.6  # ...and closing speed / ground speed >= this (heading mostly at the zone, not orbiting)
    reacquire_s: float = 120.0     # how long a lost track can be linked to a new one
    max_speed_mps: float = 25.0    # for the re-acquisition gate
    min_level: tuple = ()          # levels to watch; empty = every confirmed track
    history_s: float = 300.0
    dwell_reset_s: float = 60.0    # away from a zone's near ring this long -> its dwell starts again from 0


@dataclass
class _State:
    hist: list = field(default_factory=list)          # (t, xy or None, sigma, altitude)
    inside: dict = field(default_factory=dict)        # zone -> bool
    near_since: dict = field(default_factory=dict)    # zone -> t (start of current stay near it)
    near_total: dict = field(default_factory=dict)    # zone -> accumulated seconds near it (this visit)
    away_since: dict = field(default_factory=dict)    # zone -> t it left the near ring
    loiter_said: set = field(default_factory=set)
    approaching: dict = field(default_factory=dict)   # zone -> bool
    pending: dict = field(default_factory=dict)       # zone -> (wanted inside flag, since t)
    first_t: float = 0.0
    last_t: float = 0.0
    last_obj: dict | None = None
    origin: int | None = None                         # id of the earlier track this one continues
    alarmed: bool = False                             # reached WATCH or higher at some point


class BehaviourMonitor:
    """Feed it ``update(t, objects)`` once per step; it returns the new events of that step.

    Event dict: ``t, type, track_id, zone, reason, level, data`` where type is one of
    ``entered, left, near, loitering, approaching, receding, track_lost, reacquired``.
    """

    def __init__(self, zones=(), config: BehaviourConfig | None = None):
        self.zones = list(zones)
        names = [z.name for z in self.zones]
        if len(set(names)) != len(names):
            raise ValueError('zone names must be unique')
        self.c = config or BehaviourConfig()
        self.st: dict[int, _State] = {}
        self.lost: dict[int, _State] = {}
        self.events: list[dict] = []

    # ------------------------------------------------------------------ helpers
    def _p_inside(self, z, o):
        if isinstance(z, WorldZone):
            if not o.get('range_observable', True) or o.get('pos') is None:
                return None
            p = np.asarray(o['pos'], float)
            s = max(float(o.get('pos_sigma_m') or 0.0), 1e-3)
            pin = _phi(_signed_distance(z._poly, p[:2]) / s)
            if z.max_altitude_m is not None and o.get('altitude_m') is not None:
                pin *= _phi((z.max_altitude_m - o['altitude_m']) / s)
            return pin
        px = ((o.get('per_camera') or {}).get(z.camera) or {}).get('pixel')
        if px is None:
            return None
        return _phi(_signed_distance(z._poly, np.asarray(px, float)) / z.pixel_sigma)

    def _edge_distance(self, z, o):
        """Distance (m) from the track to the zone, 0 inside; None if not measurable."""
        if not isinstance(z, WorldZone) or not o.get('range_observable', True) or o.get('pos') is None:
            return None
        return max(-_signed_distance(z._poly, np.asarray(o['pos'], float)[:2]), 0.0)

    def _emit(self, t, typ, tid, zone, reason, o, **data):
        ev = dict(t=float(t), type=typ, track_id=int(tid), zone=zone, reason=reason,
                  level=(o or {}).get('level'), data=data)
        self.events.append(ev)
        return ev

    @staticmethod
    def _pause_zone(st, name, t):
        # An unobserved / filtered interval cannot confirm a crossing or add dwell.
        st.pending.pop(name, None)
        st.approaching.pop(name, None)
        if st.near_since.pop(name, None) is not None:
            st.away_since.setdefault(name, t)

    # ------------------------------------------------------------------ main
    def update(self, t: float, objects) -> list[dict]:
        c = self.c; out = []
        seen = set()
        for o in objects:
            tid = int(o['id'])
            if c.min_level and o.get('level') not in c.min_level:
                if tid in self.st:
                    seen.add(tid)          # still tracked, just below the watched levels: not "lost"
                    st = self.st[tid]
                    for z in self.zones:
                        self._pause_zone(st, z.name, t)
                    st.hist.clear()
                    st.last_t = t; st.last_obj = o
                continue
            seen.add(tid)
            st = self.st.get(tid)
            if st is None:
                st = self.st[tid] = _State(first_t=t)
                out += self._try_reacquire(t, tid, st, o)
            self._step(t, tid, st, o, out)
        for tid in [k for k in self.st if k not in seen]:
            st = self.st.pop(tid)
            self.lost[tid] = st
            zs = [z for z, v in st.inside.items() if v]
            if not (st.alarmed or zs or st.near_since):
                continue                                  # clutter that came and went: not worth an event
            where = f' inside {", ".join(zs)}' if zs else ''
            out.append(self._emit(t, 'track_lost', tid, zs[0] if zs else None,
                                  f'track lost{where} after {st.last_t - st.first_t:.0f} s',
                                  st.last_obj, last_seen_t=st.last_t))
        for tid in [k for k, s in self.lost.items() if t - s.last_t > c.reacquire_s]:
            del self.lost[tid]
        return out

    def _try_reacquire(self, t, tid, st, o):
        c = self.c
        if not o.get('range_observable', True) or o.get('pos') is None or not self.lost:
            return []
        p = np.asarray(o['pos'], float)
        s_new = float(o.get('pos_sigma_m') or 0.0)
        best = None
        for lid, ls in self.lost.items():
            last = next((h for h in reversed(ls.hist) if h[1] is not None), None)
            if last is None:
                continue
            gap = t - ls.last_t
            if not 0.0 < gap <= c.reacquire_s:
                continue
            d = float(np.linalg.norm(p[:2] - last[1]))
            gate = c.max_speed_mps * gap + 3.0 * (s_new + last[2])
            if d <= gate and (best is None or d / gate < best[1]):
                best = (lid, d / gate, gap, d)
        if best is None:
            return []
        lid, _, gap, d = best
        ls = self.lost.pop(lid)
        st.origin = ls.origin if ls.origin is not None else lid
        st.first_t = ls.first_t
        st.hist = list(ls.hist)
        st.near_total = dict(ls.near_total)
        st.inside = dict(ls.inside)
        st.loiter_said = set(ls.loiter_said)
        st.approaching = dict(ls.approaching)
        st.last_t = t                      # dwell does not include the gap (it was not seen)
        return [self._emit(t, 'reacquired', tid, None,
                           f'probably the same object as track {lid}: unseen for {gap:.0f} s, reappeared {d:.0f} m '
                           f'away (reachable at up to {c.max_speed_mps:.0f} m/s); dwell time carried over',
                           o, previous_id=lid, gap_s=gap, distance_m=d, origin_id=st.origin)]

    def _step(self, t, tid, st, o, out):
        c = self.c
        xy = None
        if o.get('range_observable', True) and o.get('pos') is not None:
            xy = np.asarray(o['pos'], float)[:2].copy()
        sig = float(o.get('pos_sigma_m') or 0.0)
        dt = (t - st.last_t) if st.hist else 0.0
        st.hist.append((t, xy, sig, o.get('altitude_m')))
        while st.hist and t - st.hist[0][0] > c.history_s:
            st.hist.pop(0)
        st.last_t = t; st.last_obj = o
        st.alarmed = st.alarmed or o.get('level') in _ALARM_LEVELS

        for z in self.zones:
            pin = self._p_inside(z, o)
            if pin is None:
                self._pause_zone(st, z.name, t)
                continue
            was = st.inside.get(z.name, False)
            want = (not was and pin >= c.p_enter) or (was and pin <= c.p_exit)
            if not want:
                st.pending.pop(z.name, None)
            else:
                since = st.pending.setdefault(z.name, t)
                want = t - since >= c.confirm_s - 1e-9
            if want and not was:
                st.pending.pop(z.name, None)
                st.inside[z.name] = True
                out.append(self._emit(t, 'entered', tid, z.name,
                                      f'entered {z.name} ({pin:.0%} sure, position ±{sig:.1f} m)'
                                      if isinstance(z, WorldZone) else
                                      f'entered image zone {z.name} of camera {z.camera} (no range: direction only)',
                                      o, p_inside=pin))
            elif want and was:
                st.pending.pop(z.name, None)
                st.inside[z.name] = False
                out.append(self._emit(t, 'left', tid, z.name, f'left {z.name}', o, p_inside=pin))

            # near-zone dwell (inside counts as near)
            dist = self._edge_distance(z, o)
            near = st.inside.get(z.name, False) or (dist is not None and dist <= getattr(z, 'near_m', 0.0))
            if near:
                was_near = z.name in st.near_since
                aw = st.away_since.pop(z.name, None)
                if aw is not None and t - aw >= c.dwell_reset_s:
                    st.near_total[z.name] = 0.0; st.loiter_said.discard(z.name)
                if z.name not in st.near_since:
                    st.near_since[z.name] = t
                st.near_total[z.name] = st.near_total.get(z.name, 0.0) + (dt if was_near else 0.0)
                tot = st.near_total[z.name]
                lim = getattr(z, 'loiter_s', None) or c.loiter_s
                if tot >= lim and z.name not in st.loiter_said:
                    st.loiter_said.add(z.name)
                    if isinstance(z, WorldZone):
                        where = 'inside' if st.inside.get(z.name) else f'within {z.near_m:.0f} m of'
                        reason = (f'loitering at {z.name}: {tot:.0f} s inside or within {z.near_m:.0f} m '
                                  f'(now {where} it)')
                    else:
                        reason = (f'loitering in image zone {z.name} of camera {z.camera}: {tot:.0f} s '
                                  f'(no range: direction only)')
                    out.append(self._emit(t, 'loitering', tid, z.name,
                                          reason, o, dwell_s=tot,
                                          distance_m=dist))
            else:
                if st.near_since.pop(z.name, None) is not None:
                    st.away_since[z.name] = t

            # approaching: closing speed over a window, tested against its own noise
            if dist is None:
                continue
            past = [h for h in st.hist if h[1] is not None and t - h[0] >= c.approach_window_s]
            if not past:
                continue
            h0 = past[-1]; T = t - h0[0]
            d0 = max(-_signed_distance(z._poly, h0[1]), 0.0)
            if dist == 0.0 and d0 == 0.0:
                st.approaching[z.name] = False
                continue
            closing = (d0 - dist) / T
            ground = float(np.linalg.norm(o['pos'][:2] - h0[1])) / T if o.get('pos') is not None else 0.0
            noise = sqrt(sig ** 2 + h0[2] ** 2) / T
            thr = max(c.approach_min_mps, c.approach_sigmas * noise)
            was_a = st.approaching.get(z.name, False)
            if (not was_a and closing >= thr and dist > 0 and dist / closing <= c.approach_eta_s
                    and closing >= c.approach_heading * ground):
                st.approaching[z.name] = True
                eta = dist / closing
                out.append(self._emit(t, 'approaching', tid, z.name,
                                      f'approaching {z.name}: {dist:.0f} m away, closing at {closing:.1f} m/s '
                                      f'(about {eta:.0f} s to the edge)', o,
                                      distance_m=dist, closing_mps=closing, eta_s=eta))
            elif was_a and closing <= 0.5 * thr:
                st.approaching[z.name] = False
                if closing < -thr:
                    out.append(self._emit(t, 'receding', tid, z.name,
                                          f'moving away from {z.name}: {dist:.0f} m, opening at {-closing:.1f} m/s',
                                          o, distance_m=dist, closing_mps=closing))

        # loiter anywhere (no zone): stayed within a small radius for loiter_s
        pts = [(h[0], h[1]) for h in st.hist if h[1] is not None and t - h[0] <= c.loiter_s + 1e-6]
        if pts and '*' not in st.loiter_said and t - st.first_t >= c.loiter_s and t - pts[0][0] >= 0.9 * c.loiter_s:
            P = np.array([p for _, p in pts])
            r = float(np.max(np.linalg.norm(P - P.mean(0), axis=1)))
            if r <= c.loiter_radius_m:
                st.loiter_said.add('*')
                out.append(self._emit(t, 'loitering', tid, None,
                                      f'loitering: stayed within {r:.0f} m for {t - pts[0][0]:.0f} s', o,
                                      radius_m=r, dwell_s=t - pts[0][0]))

    def status(self) -> dict:
        """Per live track: dwell near each zone, inside flags, approaching flags, linked earlier id."""
        return {tid: dict(dwell_s=dict(s.near_total), inside={k: v for k, v in s.inside.items() if v},
                          approaching={k: v for k, v in s.approaching.items() if v},
                          tracked_s=s.last_t - s.first_t, continues=s.origin)
                for tid, s in self.st.items()}
