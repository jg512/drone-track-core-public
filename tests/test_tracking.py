import numpy as np
from dronetrack import make_tracker, Tracker2D
from dronetrack.demo import load_sim, gt_at
from dronetrack.metrics import evaluate


def run_sim(seconds=20.0):
    cams, ev, gt = load_sim()
    trk = make_tracker(cams, p_detect=0.9, clutter_per_frame=2.0, sigma_px=1.0, sigma_t=0.003)
    frames, nxt = [], 2.0
    for cid, t, d, s in ev:
        if t > seconds: break
        trk.update(cid, t, d, s)
        while t >= nxt:
            out = [o for o in trk.outputs(observable_only=True) if o['drone_logodds'] > 0]
            G = gt_at(gt, nxt)
            frames.append((list(range(len(G))), G, [o['id'] for o in out], np.array([o['pos'] for o in out]).reshape(-1, 3)))
            nxt += 0.2
    return evaluate(frames, dist_thr=1.0)


def test_multiview_tracking_accuracy():
    e = run_sim()
    assert e['IDF1'] > 0.85, e
    assert e['IDSW'] <= 2, e


def test_tracking_is_deterministic():
    a, b = run_sim(8.0), run_sim(8.0)
    assert a == b


def test_tracker2d_keeps_identities_through_crossing():
    trk = Tracker2D(); ids = {}
    for f in range(90):
        t = f / 30
        a = (100 + 4 * f, 200 + 0.5 * f); b = (460 - 4 * f, 200 + 0.2 * f)      # cross at f = 45
        trk.update(t, np.array([a, b]))
        for o in trk.outputs():
            k = 'a' if np.hypot(o['pos'][0] - a[0], o['pos'][1] - a[1]) < 5 else 'b'
            ids.setdefault(k, set()).add(o['id'])
    assert len(ids['a']) == 1 and len(ids['b']) == 1 and ids['a'] != ids['b'], ids
