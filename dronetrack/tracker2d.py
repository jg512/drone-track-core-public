"""Image-plane multi-target tracker for parts of a site that only one camera covers (and for turret cameras).

When only one camera sees an object, its range is unknown and a 3D filter has to carry a bank of depth guesses;
for keeping identities that bank is the wrong model (pixel motion depends on the unknown depth). Here each
track is a constant-velocity Kalman filter in pixels, measurements are matched with the Hungarian algorithm on
Mahalanobis distance, and track management is M-of-N confirmation plus coasting. The 3D side can still be
estimated separately from the same detections.

Units: pixels and seconds. Process noise q is the white-noise acceleration density in px^2/s^3.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class Tracker2DConfig:
    sigma_px: float = 2.0        # measurement noise
    q: float = 30000.0           # px^2/s^3 at ~960 px image width (scale with width^2); flat optimum 1e4-1e5 on NPS dev
    gate_chi2: float = 13.8      # 2 dof, 99.9 %
    init_speed_px_s: float = 300.0   # prior velocity spread for a new track
    confirm_hits: int = 3        # M of the first N frames
    confirm_window: int = 5
    max_coast_s: float = 1.0     # confirmed tracks survive this long without detections
    tentative_coast_s: float = 0.15
    min_score: float = 0.0       # ignore detections below this score
    max_speed_px_s: float = 600.0   # physical limit at ~960 px width: a match may not be farther than
                                    # 3 sigma + max_speed * time since the last detection (no teleporting onto clutter)
    relink_s: float = 2.0        # a lost confirmed track can hand its ID to a new track born on its predicted path
    relink_chi2: float = 9.2     # 2 dof, 99 %


@dataclass
class Track2D:
    id: int
    x: np.ndarray                # [x, y, vx, vy]
    P: np.ndarray
    t: float
    born: float
    last_hit: float
    hits: int = 1
    frames: int = 1
    confirmed: bool = False
    score_sum: float = 0.0
    hist: list = field(default_factory=list)
    rich: list = field(default_factory=list)      # (t, x, y, score, *attrs) per detection


class Tracker2D:
    def __init__(self, cfg: Tracker2DConfig | None = None):
        self.cfg = cfg or Tracker2DConfig(); self.tracks: list[Track2D] = []; self._next = 1; self.t = None
        self.dormant: list[Track2D] = []     # recently lost confirmed tracks (for ID hand-over)

    def _predict(self, tr, t):
        dt = max(t - tr.t, 0.0)
        if dt == 0: return
        F = np.eye(4); F[0, 2] = F[1, 3] = dt
        q = self.cfg.q; G = np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]]) * q
        Q = np.zeros((4, 4)); Q[np.ix_([0, 2], [0, 2])] = G; Q[np.ix_([1, 3], [1, 3])] = G
        tr.x = F @ tr.x; tr.P = F @ tr.P @ F.T + Q; tr.t = t

    def update(self, t: float, dets: np.ndarray, scores: np.ndarray | None = None, attrs: np.ndarray | None = None):
        """dets: (N,2) pixel positions at time t; attrs: optional (N,k) per-detection extras kept in the track
        history (e.g. detector-map contrast and blob area/width/height for the track classifier).
        Returns the confirmed tracks."""
        c = self.cfg
        dets = np.asarray(dets, float).reshape(-1, 2)
        attrs = np.zeros((len(dets), 0)) if attrs is None or len(dets) == 0 else np.asarray(attrs, float).reshape(len(dets), -1)
        scores = np.ones(len(dets)) if scores is None else np.asarray(scores, float)
        keep = scores >= c.min_score; dets, scores, attrs = dets[keep], scores[keep], attrs[keep]
        for tr in self.tracks: self._predict(tr, t)
        R = np.eye(2) * c.sigma_px ** 2; H = np.zeros((2, 4)); H[0, 0] = H[1, 1] = 1
        n, m = len(self.tracks), len(dets)
        assigned_t, assigned_d = set(), set()
        if n and m:
            C = np.full((n, m), 1e6)
            for i, tr in enumerate(self.tracks):
                S = tr.P[:2, :2] + R; Si = np.linalg.inv(S); ld = np.log(np.linalg.det(S))
                d = dets - tr.x[:2]; md = np.einsum('ij,jk,ik->i', d, Si, d)
                lim = 3 * c.sigma_px + c.max_speed_px_s * max(t - tr.last_hit, 1.0 / 30)
                pred_hit = tr.x[:2] - tr.x[2:] * (t - tr.last_hit)          # where it was at its last detection
                ok = (md < c.gate_chi2) & (np.linalg.norm(dets - (tr.hist[-1][1:] if tr.hist else pred_hit), axis=1) < lim)
                # confirmed tracks are preferred over tentative ones for the same detection
                C[i, ok] = md[ok] + ld + (0.0 if tr.confirmed else 2.0)
            r, cc = linear_sum_assignment(C)
            for i, j in zip(r, cc):
                if C[i, j] >= 1e6: continue
                tr = self.tracks[i]; S = tr.P[:2, :2] + R; K = tr.P @ H.T @ np.linalg.inv(S)
                tr.x = tr.x + K @ (dets[j] - tr.x[:2]); tr.P = (np.eye(4) - K @ H) @ tr.P
                tr.last_hit = t; tr.hits += 1; tr.score_sum += scores[j]; tr.hist.append((t, *dets[j]))
                tr.rich.append((t, dets[j][0], dets[j][1], scores[j], *attrs[j]))
                assigned_t.add(i); assigned_d.add(j)
        for i, tr in enumerate(self.tracks):
            tr.frames += 1
            if not tr.confirmed and tr.hits >= c.confirm_hits and tr.frames <= c.confirm_window + c.confirm_hits:
                tr.confirmed = True
                self._relink(tr, t)
        alive = []
        for i, tr in enumerate(self.tracks):
            age = t - tr.last_hit
            if tr.confirmed and age > c.max_coast_s:
                self.dormant.append(tr); continue
            if not tr.confirmed and (age > c.tentative_coast_s or tr.frames > c.confirm_window + c.confirm_hits): continue
            alive.append(tr)
        self.tracks = alive
        for j in range(m):
            if j in assigned_d: continue
            P = np.diag([c.sigma_px ** 2, c.sigma_px ** 2, c.init_speed_px_s ** 2, c.init_speed_px_s ** 2])
            self.tracks.append(Track2D(self._next, np.r_[dets[j], 0, 0], P, t, t, t, score_sum=scores[j], hist=[(t, *dets[j])],
                                       rich=[(t, dets[j][0], dets[j][1], scores[j], *attrs[j])]))
            self._next += 1
        self.dormant = [d for d in self.dormant if t - d.last_hit <= c.relink_s]
        self.t = t
        return [tr for tr in self.tracks if tr.confirmed]

    def _relink(self, tr, t):
        """A newly confirmed track that starts where a recently lost track should be now takes over its ID
        (one ID per object across short gaps). Best candidate by Mahalanobis distance of the new track's first
        detection to the lost track's prediction at that time; only if no live confirmed track holds that ID."""
        c = self.cfg; t0, x0, y0 = tr.hist[0]; best = None
        for d in self.dormant:
            if d.last_hit >= t0: continue
            dd = Track2D(d.id, d.x.copy(), d.P.copy(), d.t, d.born, d.last_hit)
            self._predict(dd, t0)
            S = dd.P[:2, :2] + np.eye(2) * c.sigma_px ** 2; r = np.array([x0, y0]) - dd.x[:2]
            md = float(r @ np.linalg.solve(S, r))
            if md < c.relink_chi2 and (best is None or md < best[0]): best = (md, d)
        if best is not None:
            d = best[1]; tr.id = d.id; tr.born = d.born; tr.rich = d.rich + tr.rich; self.dormant.remove(d)

    def outputs(self, coasting=True):
        """Confirmed tracks: id, position, velocity, position sigma. coasting=False hides tracks not seen this frame."""
        return [dict(id=tr.id, pos=tr.x[:2].copy(), vel=tr.x[2:].copy(), sigma=float(np.sqrt(np.trace(tr.P[:2, :2]) / 2)),
                     coasting=tr.last_hit < tr.t) for tr in self.tracks if tr.confirmed and (coasting or tr.last_hit >= tr.t)]


def tracks_for_classifier(dets_per_frame, fps=30.0, min_len=30, cfg: Tracker2DConfig | None = None):
    """Run Tracker2D over per-frame detection arrays [x, y, score, contrast, area, w, h] and return finished
    tracks in the classifier's format (xy, p, c, a, f), like the simple linker used before."""
    trk = Tracker2D(cfg); done = {}
    for f, D in enumerate(dets_per_frame):
        D = np.asarray(D, float).reshape(-1, 7) if len(D) else np.zeros((0, 7))
        trk.update(f / fps, D[:, :2], D[:, 2], D[:, 3:7])
        for tr in trk.tracks + trk.dormant:
            if tr.confirmed: done[tr.id] = tr
    out = []
    for tr in done.values():
        r = tr.rich
        if len(r) < min_len: continue
        fr = [int(round(x[0] * fps)) for x in r]
        keep = np.r_[True, np.diff(fr) > 0]
        r = [x for x, k in zip(r, keep) if k]
        out.append(dict(xy=[np.array(x[1:3]) for x in r], p=[x[3] for x in r], c=[x[4] for x in r],
                        a=[np.array(x[5:8]) for x in r], f=[int(round(x[0] * fps)) for x in r]))
    return out
