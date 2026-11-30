"""The one-object entry point works end to end on the bundled single-camera clip."""
from pathlib import Path
import numpy as np
import cv2
import dronetrack as dt
from dronetrack.demo import DATA, load_clip_gt



def test_pipeline_single_camera_follows_the_drones():
    cap = cv2.VideoCapture(str(DATA / 'sky_clip.mp4'))
    W, H, fps = int(cap.get(3)), int(cap.get(4)), cap.get(5)
    gt = load_clip_gt()
    pipe = dt.Pipeline.single_camera(W, H)
    f = hits = n = 0
    while True:
        ok, frame = cap.read()
        if not ok: break
        pipe.process(0, f / fps, frame)
        if f >= 50 and f % 10 == 0:
            objs = [o['per_camera'][0]['pixel'] for o in pipe.objects() if o['per_camera'][0]['pixel'] is not None]
            for _, kind, x, y in gt.get(f, []):
                if kind != 'drone': continue
                n += 1
                hits += any(np.hypot(px[0] - x, px[1] - y) < 15 for px in objs)
        f += 1
    assert n > 0 and hits / n >= 0.7
    assert all('level' in o for o in pipe.objects())


def test_feedback_and_undo_are_immediate_without_new_frames(monkeypatch):
    pipe = dt.Pipeline.single_camera(640, 480)
    pipe._t = 12.0
    monkeypatch.setattr(pipe.tracker, 'outputs', lambda: [dict(id=17, range_observable=False, pos=None)])
    pipe.alarm.state[17] = dict(tier='DRONE_single', S=7.0)
    pipe._levels[17] = pipe.alarm._apply_operator(
        dict(id=17, tier='DRONE_single', pos=None, why='model evidence', sprt=7.0), 12.0)

    pipe.feedback(17, 'not_drone')
    assert pipe.objects()[0]['level'] == 'dismissed'
    pipe.feedback(17, 'drone')
    confirmed = pipe.objects()[0]
    assert confirmed['level'] == 'DRONE_single'
    assert confirmed['why'] == 'operator confirmed drone at 12.0 s; model evidence'
    pipe.feedback(17, 'clear')
    cleared = pipe.objects()[0]
    assert cleared['level'] == 'DRONE_single' and cleared['why'] == 'model evidence'
    assert cleared['operator'] is None and cleared['evidence'] == 7.0
    assert pipe.alarm.state[17]['S'] == 7.0
    assert [e['label'] for e in pipe.feedback_log] == ['not_drone', 'drone', 'clear']
