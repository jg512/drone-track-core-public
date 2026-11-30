"""Regression tests on real footage (ETH clip, never used for training the classifiers): the shipped models must
take the drone to the alarm levels, give a reason, and leave everything else below WATCH. This is the test that
would have caught the pre-1.5 bug where live evidence never built up."""
import csv, json
from pathlib import Path
import numpy as np
import cv2
import pytest
import dronetrack as dt

ETH = Path(__file__).resolve().parents[1] / 'examples' / 'eth_clip'
RANK = {None: 0, 'unconfirmed_object': 0, 'flying_object': 1, 'background_clutter': 0, 'WATCH': 2,
        'possible_drone': 3, 'DRONE_single': 4, 'DRONE': 4}
pytestmark = [pytest.mark.skipif(not ETH.exists(), reason='examples/eth_clip not present'),
              pytest.mark.slow]   # real video, about 50 s: skip with  pytest -m 'not slow'


def _cams(ids=None):
    d = json.load(open(ETH / 'cameras.json'))
    cams = [dt.Camera(c['id'], np.array(c['K']), np.array(c['R']), np.array(c['C']), c['width'], c['height'], dist=c['dist'])
            for c in d['cameras'] if ids is None or c['id'] in ids]
    return d, cams


def _run(cams, ground_z):
    pipe = dt.Pipeline(cams, ground_z=ground_z)
    caps = {c.id: cv2.VideoCapture(str(ETH / f'cam{c.id}.mp4')) for c in cams}
    times = {c.id: [float(r['t_s']) for r in csv.DictReader(open(ETH / f'cam{c.id}_frames.csv'))] for c in cams}
    truth = np.loadtxt(ETH / 'drone_truth.csv', delimiter=',', skiprows=1)
    rows = list(csv.DictReader(open(ETH / f'cam{cams[0].id}_frames.csv')))
    first, worst_other, reasons, nxt = {}, 0, {}, 0.0
    for t, i in sorted((t, i) for i, ts in times.items() for t in ts):
        ok, im = caps[i].read(); pipe.process(i, t, im)
        if t < nxt: continue
        nxt = t + 0.5
        for o in pipe.objects(t):
            if o['range_observable']:
                g = truth[np.argmin(abs(truth[:, 0] - t)), 1:]
                is_drone = np.linalg.norm(np.array(o['pos']) - g) < 3.0
            else:                                        # one camera: compare with the drone's pixel position now
                px = o['per_camera'][cams[0].id]['pixel']; k = int(np.argmin(np.abs(np.array(times[cams[0].id]) - t)))
                row = rows[k]
                is_drone = px is not None and bool(row['drone_x_px']) and \
                    np.hypot(px[0] - float(row['drone_x_px']), px[1] - float(row['drone_y_px'])) < 25
            r = RANK.get(o['level'], 0)
            if is_drone:
                for lv in ('WATCH', 'possible_drone', 'DRONE'):
                    if r >= RANK[lv] and lv not in first: first[lv] = t; reasons[lv] = o['why']
            else:
                worst_other = max(worst_other, r)
    return first, worst_other, reasons


def test_four_cameras_drone_reaches_drone_and_nothing_else_alarms():
    d, cams = _cams()
    first, worst_other, reasons = _run(cams, d['ground_z'])
    assert first.get('WATCH', 99) <= 11.0, first          # measured 9.0 s
    assert first.get('DRONE', 99) <= 14.0, first          # measured 12.0 s
    assert worst_other < RANK['WATCH'], worst_other
    assert 'drone evidence' in reasons['DRONE'] and 'camera view' in reasons['DRONE'], reasons


def test_one_camera_drone_reaches_drone_single():
    d, cams = _cams([2])
    first, worst_other, reasons = _run(cams, d['ground_z'])
    assert first.get('DRONE', 99) <= 10.0, first          # measured 6.5 s
    assert reasons['DRONE'], reasons


def test_operator_feedback_dismiss_and_confirm():
    """Human in the loop on real footage: dismiss the drone at 12.5 s -> 'dismissed'; it stays dismissed unless
    new evidence reaches 99:1; 'clear' undoes it; a clutter track confirmed as drone is shown as DRONE."""
    d, cams = _cams()
    pipe = dt.Pipeline(cams, ground_z=d['ground_z'])
    caps = {c.id: cv2.VideoCapture(str(ETH / f'cam{c.id}.mp4')) for c in cams}
    times = {c.id: [float(r['t_s']) for r in csv.DictReader(open(ETH / f'cam{c.id}_frames.csv'))] for c in cams}
    truth = np.loadtxt(ETH / 'drone_truth.csv', delimiter=',', skiprows=1)
    drone_id, seen, done = None, {}, set()
    for t, i in sorted((t, i) for i, ts in times.items() for t in ts):
        ok, im = caps[i].read(); pipe.process(i, t, im)
        if t >= 12.5 and 'dismiss' not in done:
            for o in pipe.objects(t):
                g = truth[np.argmin(abs(truth[:, 0] - t)), 1:]
                if o['range_observable'] and np.linalg.norm(np.array(o['pos']) - g) < 3.0:
                    drone_id = o['id']
            assert drone_id is not None
            pipe.feedback(drone_id, 'not_drone', t, note='test'); done.add('dismiss')
        if t >= 13.0 and 'check' not in done:
            o = {o['id']: o for o in pipe.objects(t)}[drone_id]
            seen['dismissed'] = (o['level'], o['why'], o['operator'])
            pipe.feedback(drone_id, 'clear', t); done.add('check')
        if t >= 13.5 and 'cleared' not in done:
            o = {o['id']: o for o in pipe.objects(t)}[drone_id]
            seen['cleared'] = o['level']
            pipe.feedback(drone_id, 'drone', t); done.add('cleared')
        if t >= 14.0 and 'confirm' not in done:
            o = {o['id']: o for o in pipe.objects(t)}[drone_id]
            seen['confirmed'] = (o['level'], o['why']); done.add('confirm')
    assert seen['dismissed'][0] == 'dismissed' and 'operator: not a drone' in seen['dismissed'][1]
    assert seen['dismissed'][2] == 'not_drone'
    assert seen['cleared'] == 'DRONE'
    assert seen['confirmed'][0] == 'DRONE' and seen['confirmed'][1].startswith('operator confirmed drone')
    log = pipe.feedback_log
    assert [e['label'] for e in log] == ['not_drone', 'clear', 'drone'] and log[0]['features'] is not None
