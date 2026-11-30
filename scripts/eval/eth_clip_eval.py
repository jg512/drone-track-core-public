"""Regenerate the bundled-clip results table from examples/eth_clip (no download needed).

    python scripts/eval/eth_clip_eval.py            # prints a markdown table, about 2 minutes

For every camera subset (4, 3, 2 cameras, each single camera): time to WATCH / possible drone / DRONE for the real
drone, how many tracks the drone got (ID splits), median 3D error against the RTK truth (multi-camera), and the
worst level any other track reached. The clip is 15 s of the ETH dataset-2 test half; the detector CNN saw the
first half of the same flight, the classifier never saw ETH (see docs/limits.md).
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import dronetrack as dt

ETH = ROOT / 'examples' / 'eth_clip'
PIPE_KW = {'hires': True} if '--hires' in sys.argv else {}   # --hires: force the high-resolution front end on
HZ = float(sys.argv[sys.argv.index('--hz') + 1]) if '--hz' in sys.argv else None   # --hz 10: feed each camera at most 10 frames/s
RANK = {None: -1, 'unconfirmed_object': 0, 'flying_object': 1, 'WATCH': 1.5, 'possible_drone': 2, 'DRONE_single': 2.5,
        'DRONE': 3}


def run(ids):
    d = json.load(open(ETH / 'cameras.json'))
    cams = [dt.Camera(c['id'], np.array(c['K']), np.array(c['R']), np.array(c['C']), c['width'], c['height'],
                      dist=c['dist']) for c in d['cameras'] if c['id'] in ids]
    pipe = dt.Pipeline(cams, ground_z=d['ground_z'], **PIPE_KW)
    caps = {c.id: cv2.VideoCapture(str(ETH / f'cam{c.id}.mp4')) for c in cams}
    times = {c.id: [float(r['t_s']) for r in csv.DictReader(open(ETH / f'cam{c.id}_frames.csv'))] for c in cams}
    rows = {c.id: list(csv.DictReader(open(ETH / f'cam{c.id}_frames.csv'))) for c in cams}
    truth = np.loadtxt(ETH / 'drone_truth.csv', delimiter=',', skiprows=1)
    first, errs, drone_ids, worst, nxt = {}, [], set(), {}, 0.0
    last_fed = {}
    for t, i in sorted((t, i) for i, ts in times.items() for t in ts):
        ok, im = caps[i].read()
        if HZ and t - last_fed.get(i, -1e9) < 1.0 / HZ - 1e-6:
            continue
        last_fed[i] = t; pipe.process(i, t, im)
        if t < nxt:
            continue
        nxt = t + 0.25
        g = truth[np.argmin(abs(truth[:, 0] - t)), 1:]
        for o in pipe.objects(t):
            if o['range_observable']:
                e = float(np.linalg.norm(np.array(o['pos']) - g)); is_d = e < 3.0
            else:
                c0 = cams[0].id; k = int(np.argmin(np.abs(np.array(times[c0]) - t))); r = rows[c0][k]
                px = o['per_camera'][c0]['pixel']
                is_d = px is not None and bool(r['drone_x_px']) and \
                    np.hypot(px[0] - float(r['drone_x_px']), px[1] - float(r['drone_y_px'])) < 25
                e = None
            if is_d:
                drone_ids.add(o['id'])
                if e is not None: errs.append(e)
                for lv in ('WATCH', 'possible_drone', 'DRONE'):
                    need = RANK['DRONE_single'] if (lv == 'DRONE' and len(cams) == 1) else RANK[lv]
                    if RANK.get(o['level'], 0) >= need and lv not in first: first[lv] = t
            if RANK.get(o['level'], 0) > RANK.get(worst.get(o['id']), -1):
                worst[o['id']] = o['level']
    # a track counts as "other" only if it never matched the drone (a drone track that drifts > 3 m for a moment
    # is a position error, not a second object)
    others = [lv for k, lv in worst.items() if k not in drone_ids]
    other = max(others, key=lambda lv: RANK.get(lv, 0), default=None)
    return dict(first=first, ids=len(drone_ids), err=float(np.median(errs)) if errs else None, other=other)


def main():
    subsets = [(0, 1, 2, 3), (0, 1, 2), (1, 2, 3), (0, 2), (1, 3), (0,), (1,), (2,), (3,)]
    print('| cameras | WATCH | possible drone | DRONE (one camera: DRONE_single) | drone track IDs | median 3D error | worst other track |')
    print('|---|---|---|---|---|---|---|')
    for s in subsets:
        r = run(s)
        f = lambda k: f"{r['first'][k]:.1f} s" if k in r['first'] else 'no'
        err = '-' if r['err'] is None else f"{r['err']:.2f} m"
        print(f"| {','.join(map(str, s))} | {f('WATCH')} | {f('possible_drone')} | {f('DRONE')} | {r['ids']} | "
              f"{err} | {r['other'] or '-'} |", flush=True)


if __name__ == '__main__':
    main()
