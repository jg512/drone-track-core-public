"""Record a run once (tracks, events, zones, cameras), replay it for plots and animations without rerunning.

    rec = RunRecorder(cameras, zones, ground_z)
    for each step: rec.add(t, pipe.objects(t), monitor.update(t, objs))
    rec.save('run.json.gz');  run = RunRecording.load('run.json.gz')
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

from .behaviour import WorldZone, ImageZone
from .camera import Camera

__all__ = ['RunRecorder', 'RunRecording', 'incident_report']

_KEEP = ('id', 'pos', 'vel', 'cov', 'pos_sigma_m', 'range_observable', 'speed_mps', 'altitude_m', 'heading_deg',
         'level', 'why', 'evidence', 'drone_probability', 'nuisance', 'seen_by')


def _jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


def _slim(o):
    d = {k: o.get(k) for k in _KEEP if k in o}
    pc = o.get('per_camera') or {}
    d['pixels'] = {str(k): v.get('pixel') for k, v in pc.items() if v.get('pixel') is not None}
    return _jsonable(d)


def _cam_dict(c):
    return dict(id=c.id, K=c.K, R=c.R, C=c.C, width=c.w, height=c.h, dist=getattr(c, 'dist', None))


def _zone_dict(z):
    if isinstance(z, WorldZone):
        return dict(type='world', name=z.name, polygon=z.polygon, max_altitude_m=z.max_altitude_m, near_m=z.near_m,
                    kind=z.kind, min_altitude_m=z.min_altitude_m, loiter_s=z.loiter_s)
    return dict(type='image', name=z.name, camera=z.camera, polygon=z.polygon, pixel_sigma=z.pixel_sigma)


class RunRecording:
    """A replayable run: ``frames`` is a list of (t, objects, events)."""

    def __init__(self, cameras, zones, ground_z, frames, meta=None):
        self.cameras, self.zones, self.ground_z, self.frames = list(cameras), list(zones), float(ground_z), frames
        self.meta = meta or {}

    @property
    def world_zones(self):
        return [z for z in self.zones if isinstance(z, WorldZone)]

    def index_at(self, t):
        ts = [f[0] for f in self.frames]
        return int(np.clip(np.searchsorted(ts, t, side='right') - 1, 0, len(ts) - 1))

    def trail(self, track_id, until_t, since_t=-np.inf):
        """(N, 3) positions of one 3D track up to a time."""
        P = [o['pos'] for t, objs, _ in self.frames if since_t <= t <= until_t
             for o in objs if o['id'] == track_id and o.get('range_observable', True) and o.get('pos') is not None]
        return np.array(P, float).reshape(-1, 3)

    def events_until(self, t):
        return [e for ft, _, evs in self.frames if ft <= t for e in evs]

    def save(self, path):
        path = Path(path)
        d = dict(ground_z=self.ground_z, meta=self.meta, cameras=[_jsonable(_cam_dict(c)) for c in self.cameras],
                 zones=[_jsonable(_zone_dict(z)) for z in self.zones],
                 frames=[[t, _jsonable(objs), _jsonable(evs)] for t, objs, evs in self.frames])
        raw = json.dumps(d).encode()
        path.write_bytes(gzip.compress(raw) if path.suffix == '.gz' else raw)

    @classmethod
    def load(cls, path):
        path = Path(path); raw = path.read_bytes()
        d = json.loads(gzip.decompress(raw) if path.suffix == '.gz' else raw)
        cams = [Camera(c['id'], np.array(c['K']), np.array(c['R']), np.array(c['C']), c['width'], c['height'],
                       dist=None if c.get('dist') is None else np.array(c['dist'])) for c in d['cameras']]
        zones = []
        for z in d['zones']:
            t = z.pop('type')
            zones.append(WorldZone(**z) if t == 'world' else ImageZone(**z))
        frames = [(t, [dict(o, pos=None if o.get('pos') is None else np.array(o['pos']),
                            vel=None if o.get('vel') is None else np.array(o['vel']),
                            cov=None if o.get('cov') is None else np.array(o['cov'])) for o in objs], evs)
                  for t, objs, evs in d['frames']]
        return cls(cams, zones, d['ground_z'], frames, d.get('meta'))


class RunRecorder(RunRecording):
    def __init__(self, cameras, zones=(), ground_z=0.0, meta=None):
        super().__init__(cameras, zones, ground_z, [], meta)

    def add(self, t, objects, events=()):
        objs = [_slim(o) for o in objects]
        for o in objs:
            for k in ('pos', 'vel', 'cov'):
                if o.get(k) is not None:
                    o[k] = np.asarray(o[k], float)
        self.frames.append((float(t), objs, list(events)))


def incident_report(run: RunRecording, track_id: int, include_linked: bool = True) -> dict:
    """Factual record of one object for an incident file: level changes with their reasons, behaviour events, a
    position track (3D tracks) and summary numbers. No risk judgement: the operator application adds that.
    Tracks linked by re-acquisition (event 'reacquired') are followed when include_linked is True."""
    ids = {int(track_id)}
    if include_linked:
        changed = True
        while changed:
            changed = False
            for e in run.events_until(np.inf):
                if e['type'] == 'reacquired':
                    a, b = int(e['track_id']), int(e['data']['previous_id'])
                    if (a in ids) != (b in ids):
                        ids |= {a, b}; changed = True
    levels, path, last_lvl = [], [], None
    first_t = last_t = None
    for t, objs, _ in run.frames:
        for o in objs:
            if o['id'] not in ids:
                continue
            first_t = t if first_t is None else first_t; last_t = t
            if o.get('level') != last_lvl:
                levels.append(dict(t=t, track_id=o['id'], level=o.get('level'), why=o.get('why', ''),
                                   drone_probability=o.get('drone_probability')))
                last_lvl = o.get('level')
            if o.get('range_observable', True) and o.get('pos') is not None:
                p = np.asarray(o['pos'], float)
                path.append(dict(t=t, x=round(float(p[0]), 2), y=round(float(p[1]), 2),
                                 altitude_m=None if o.get('altitude_m') is None else round(float(o['altitude_m']), 2),
                                 sigma_m=None if o.get('pos_sigma_m') is None else round(float(o['pos_sigma_m']), 2)))
    events = [e for e in run.events_until(np.inf) if e['track_id'] in ids]
    order = ['unconfirmed_object', 'flying_object', 'WATCH', 'possible_drone', 'DRONE_single', 'DRONE']
    top = max((l['level'] for l in levels if l['level'] in order), key=order.index, default=None)
    zones = sorted({e['zone'] for e in events if e.get('zone')})
    return _jsonable(dict(track_ids=sorted(ids), first_seen_t=first_t, last_seen_t=last_t,
                          duration_s=None if first_t is None else last_t - first_t, highest_level=top,
                          zones_involved=zones, level_changes=levels, events=events, path=path,
                          note='Facts from the tracker and behaviour layer; no risk assessment.'))
