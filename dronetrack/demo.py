"""Helpers to load the small synthetic data in dronetrack/data/ (used by the tests and the notebook)."""
from __future__ import annotations
import json, csv
from pathlib import Path
import numpy as np
from .camera import Camera

DATA = Path(__file__).resolve().parent / 'data'


def load_sim(path=DATA / 'sim_4cam.npz'):
    """Returns (cameras, events, gt). events: list of (cam_id, t, detections Nx2, scores N) in time order.
    gt: dict(t=times, drones=(n_drones, T, 3), birds=(n_birds, T, 3))."""
    z = np.load(path, allow_pickle=True)
    cams = [Camera(c['id'], np.array(c['K']), np.array(c['R']), np.array(c['C']), c['w'], c['h'], c['time_offset'])
            for c in json.loads(str(z['cams']))]
    ev = [(int(c), float(t), np.asarray(d, float).reshape(-1, 2), np.asarray(s, float))
          for c, t, d, s in zip(z['ev_cam'], z['ev_t'], z['ev_det'], z['ev_score'])]
    return cams, ev, dict(t=z['gt_t'], drones=z['gt_drones'], birds=z['gt_birds'])


def gt_at(gt, t, birds=False):
    src = gt['birds'] if birds else gt['drones']
    i = int(np.clip(np.searchsorted(gt['t'], t), 0, len(gt['t']) - 1))
    return src[:, i]


def load_clip_gt(path=DATA / 'sky_clip_gt.csv'):
    """frame -> list of (object id, kind, x, y)"""
    out = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            out.setdefault(int(r['frame']), []).append((int(r['object']), r['kind'], float(r['x']), float(r['y'])))
    return out
