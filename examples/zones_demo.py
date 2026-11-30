"""Zones, behaviour events and 2D / 3D views, as an animation.

    python examples/zones_demo.py --scenario loiter --out docs/assets/zones_loiter.gif
    python examples/zones_demo.py --scenario eth    --out docs/assets/zones_eth.gif

loiter: the challenge scenario, synthetic: a drone circles near a fuel depot for 3 minutes, then flies to a
        restricted zone. Track states come from a simple model (no video), so this shows the behaviour layer
        and the views, not detection.
eth:    the bundled real 4-camera clip (examples/eth_clip) through the full pipeline, with a small "depot" and
        "restricted" zone placed in that site's coordinates (the site is only about 50 m across).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dronetrack as dt
from dronetrack.behaviour import BehaviourMonitor, BehaviourConfig, WorldZone
from dronetrack.camera import look_at
from dronetrack.record import RunRecorder
from dronetrack import viz

ETH = Path(__file__).resolve().parent / 'eth_clip'


def loiter_cameras():
    K = np.array([[900.0, 0, 640], [0, 900.0, 360], [0, 0, 1]])
    cams = []
    for i, (C, tgt) in enumerate([((-120, -100, 3), (60, 20, 30)), ((280, -90, 3), (120, 20, 30)),
                                  ((-100, 160, 3), (80, 10, 30)), ((300, 150, 3), (150, 20, 30))]):
        R = look_at(np.array(C, float), np.array(tgt, float))
        cams.append(dt.Camera(i, K, R, np.array(C, float), 1280, 720))
    return cams


def loiter_then_approach(dt_s=0.5, seed=0):
    """The brief's scenario as track states: circle the depot for 180 s, then fly to the restricted zone."""
    rng = np.random.default_rng(seed)
    out, t = [], 0.0
    for k in range(int(180 / dt_s)):
        a = k * dt_s / 20.0
        p = np.array([20 + 45 * np.cos(a), 15 + 45 * np.sin(a), 35.0]) + rng.normal(0, 0.3, 3)
        v = np.array([-45 * np.sin(a), 45 * np.cos(a), 0]) / 20.0
        lvl = 'WATCH' if t < 8 else ('possible_drone' if t < 14 else 'DRONE')
        out.append((t, p, v, lvl)); t += dt_s
    p = out[-1][1].copy()
    goal = np.array([300.0, 30.0, 35.0])                 # beyond the zone, so the heading never flips
    while p[0] < 250:
        d = goal - p; v = 8.0 * d / np.linalg.norm(d)
        p = p + v * dt_s + rng.normal(0, 0.3, 3)
        out.append((t, p.copy(), v, 'DRONE')); t += dt_s
    return out


def run_loiter():
    cams = loiter_cameras()
    zones = [WorldZone('fuel depot', [(0, 0), (40, 0), (40, 30), (0, 30)], max_altitude_m=60, near_m=60, kind='asset'),
             WorldZone('restricted zone', [(200, 0), (260, 0), (260, 60), (200, 60)], max_altitude_m=120, near_m=50,
                       kind='restricted')]
    mon = BehaviourMonitor(zones)
    rec = RunRecorder(cams, zones, ground_z=0.0, meta=dict(scenario='loiter'))
    for t, p, v, lvl in loiter_then_approach():
        cov = np.diag([1.0, 1.0, 1.5]) ** 2
        o = dict(id=1, pos=p, vel=v, cov=cov, pos_sigma_m=1.5, range_observable=True, speed_mps=float(np.linalg.norm(v)),
                 altitude_m=float(p[2]), level=lvl, why='(synthetic scenario)')
        rec.add(t, [o], mon.update(t, [o]))
    return rec, ((-130, -120), (320, 180))


def run_eth():
    import cv2
    d = json.load(open(ETH / 'cameras.json'))
    cams = [dt.Camera(c['id'], np.array(c['K']), np.array(c['R']), np.array(c['C']), c['width'], c['height'],
                      dist=c['dist']) for c in d['cameras']]
    gz = d['ground_z']
    zones = [WorldZone('depot', [(-4, -34), (6, -34), (6, -24), (-4, -24)], max_altitude_m=30, near_m=6, kind='asset'),
             WorldZone('restricted', [(-8, -8), (4, -8), (4, 2), (-8, 2)], max_altitude_m=30, near_m=6)]
    # the site is ~50 m across and the clip 15 s long, so times are scaled down from the 3-minute brief
    mon = BehaviourMonitor(zones, BehaviourConfig(loiter_s=5, loiter_radius_m=4, approach_eta_s=10,
                                                  approach_min_mps=0.5))
    pipe = dt.Pipeline(cams, ground_z=gz)
    caps = {c.id: cv2.VideoCapture(str(ETH / f'cam{c.id}.mp4')) for c in cams}
    times = {c.id: [float(r['t_s']) for r in csv.DictReader(open(ETH / f'cam{c.id}_frames.csv'))] for c in cams}
    rec = RunRecorder(cams, zones, gz, meta=dict(scenario='eth'))
    nxt = 0.0; latest, snaps = {}, {}
    for t, i in sorted((t, i) for i, ts in times.items() for t in ts):
        ok, im = caps[i].read(); pipe.process(i, t, im)
        latest[i] = im
        if t >= nxt:
            nxt = t + 0.25
            objs = pipe.objects(t)
            rec.add(t, objs, mon.update(t, objs))
            snaps[round(t, 2)] = {k: cv2.resize(v, (320, 180), interpolation=cv2.INTER_AREA) for k, v in latest.items()}
    keys = np.array(sorted(snaps))
    rec.images_at = lambda tq: snaps[keys[np.argmin(np.abs(keys - tq))]]
    return rec, ((-30, -45), (25, 10))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenario', choices=['loiter', 'eth'], default='loiter')
    ap.add_argument('--out', default=None)
    ap.add_argument('--save-run', default=None, help='also save the recording (.json.gz)')
    a = ap.parse_args()
    rec, ext = run_loiter() if a.scenario == 'loiter' else run_eth()
    if a.save_run:
        rec.save(a.save_run)
    for e in rec.events_until(1e9):
        print(f"{e['t']:6.1f} s  #{e['track_id']}  {e['type']:<12} {e['reason']}")
    if a.out:
        if a.scenario == 'loiter':
            n = viz.animate(rec, a.out, fps=6, step_s=6.0, extent=ext, eta_rings_s=(10, 30), ring_speed_mps=8.0,
                            tail_s=240, fov_range_m=250)
        else:
            n = viz.animate(rec, a.out, fps=6, step_s=0.5, extent=ext, eta_rings_s=(3, 6), ring_speed_mps=3.0,
                            tail_s=15, fov_range_m=40, images_at=rec.images_at)
        print('wrote', a.out, n, 'frames')


if __name__ == '__main__':
    main()
