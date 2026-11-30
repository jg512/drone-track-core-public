"""dronetrack.runner: lock-step replay equals in-process; live mode drops (counted) instead of blocking; clean exit."""
import csv, json, time, threading
import multiprocessing as mp
from pathlib import Path
import numpy as np
import cv2
import dronetrack as dt
from dronetrack.runner import MultiProcessRunner, _wait_ready

E = Path(__file__).resolve().parents[1] / 'examples' / 'eth_clip'


def _setup(ids=(1, 2), n=60):
    d = json.load(open(E / 'cameras.json'))
    cams = [dt.Camera(c['id'], np.array(c['K']), np.array(c['R']), np.array(c['C']), c['width'], c['height'], dist=c['dist'])
            for c in d['cameras'] if c['id'] in ids]
    times = {c.id: [float(r['t_s']) for r in csv.DictReader(open(E / f'cam{c.id}_frames.csv'))][:n] for c in cams}
    return cams, times, d['ground_z']


def _snap(p, t):
    return [(o['id'], o['level'], None if o.get('pos') is None else tuple(np.round(o['pos'], 6))) for o in p.objects(t)]


def test_replay_identical_to_in_process():
    cams, times, gz = _setup()
    ref = dt.Pipeline(cams, ground_z=gz); caps = {c.id: cv2.VideoCapture(str(E / f'cam{c.id}.mp4')) for c in cams}; R = []
    for t, i in sorted((t, i) for i, ts in times.items() for t in ts):
        ok, im = caps[i].read(); ref.process(i, t, im); R.append(_snap(ref, t))
    with MultiProcessRunner(cams, {c.id: str(E / f'cam{c.id}.mp4') for c in cams}, dict(ground_z=gz)) as r:
        M = [_snap(r.pipeline, t) for t, i in r.replay(times)]
        procs = list(r._procs.values())
    assert M == R
    assert all(not p.is_alive() for p in procs)                    # clean shutdown


def test_live_drops_instead_of_blocking():
    cams, _, gz = _setup(ids=(2,))
    with MultiProcessRunner(cams, {2: str(E / 'cam2.mp4')}, dict(ground_z=gz), live=True, queue_len=1) as r:
        r.live_run(2.0, on_step=lambda t, c: time.sleep(0.2))       # a fusion side far too slow for 50 fps
        dropped = r.dropped[2]
        procs = list(r._procs.values())
    assert dropped > 0
    assert all(not p.is_alive() for p in procs)


def test_live_run_waits_for_worker_startup():
    """A worker that takes a while to start must not eat the live_run window (the flake in this file)."""
    ctx = mp.get_context('spawn')
    events = {0: ctx.Event(), 1: ctx.Event()}
    threading.Timer(0.25, lambda: [e.set() for e in events.values()]).start()
    t0 = time.monotonic()
    assert _wait_ready(events.values(), 2.0)
    assert time.monotonic() - t0 >= 0.2
    assert not _wait_ready([ctx.Event()], 0.05)              # a camera that never starts cannot hang the caller
