import numpy as np
from dronetrack.mot2d import Mot2D, Mot2DConfig, merge_contained

W, H, N = 960, 540, 120


def truth(f):
    """Two targets that cross in the middle of the image around frame 60."""
    a = np.array([200.0 + 4.0 * f, 150.0 + 2.0 * f])
    b = np.array([700.0 - 4.5 * f, 380.0 - 1.8 * f])
    return a, b


def run(shift=None, seed=0):
    rng = np.random.default_rng(seed)
    trk = Mot2D(Mot2DConfig(fps=30.0, width=W))
    cam = np.zeros(2)
    for f in range(N):
        if shift is not None:
            cam = cam + shift
        dets = [(*(p + rng.normal(0, 0.7, 2) + cam), 0.8, 8.0, 6.0) for p in truth(f) if rng.random() > 0.2]
        dets += [(rng.uniform(0, W), rng.uniform(0, H), rng.uniform(0.5, 1.0), 6.0, 6.0) for _ in range(3)]   # clutter
        trk.step(dets, shift)
    return trk.finalize()


def nearest(tracks, f, p):
    """Id of the reported track closest to p in frame f, and its distance."""
    best = (None, np.inf)
    for tr in tracks:
        k = f - tr.frames[0]
        if 0 <= k < len(tr.frames):
            d = float(np.hypot(*(tr.xy[k] - p)))
            if d < best[1]:
                best = (tr.id, d)
    return best


def test_crossing_targets_keep_ids_and_clutter_is_dropped():
    tracks = run()
    assert len(tracks) == 2, [(t.id, len(t.frames)) for t in tracks]         # nothing born on clutter is reported
    for k in (0, 1):
        ids, err = zip(*[nearest(tracks, f, truth(f)[k]) for f in range(5, N - 5)])
        assert len(set(ids)) == 1, set(ids)                                   # one id before and after the crossing
        assert np.median(err) < 1.0 and max(err) < 4.0, (np.median(err), max(err))
    a = {nearest(tracks, 20, truth(20)[0])[0], nearest(tracks, 20, truth(20)[1])[0]}
    assert len(a) == 2                                                        # and they are two different ids


def test_tracks_start_at_the_first_detection_and_fill_gaps():
    tracks = run()
    for tr in tracks:
        assert tr.frames[0] <= 2 and tr.frames[-1] >= N - 3                   # reported from the first detection on
        assert (np.diff(tr.frames) == 1).all() and not tr.detected.all()      # missed frames are filled in
        assert tr.detected[0] and tr.detected[-1]


def test_camera_shift_is_compensated():
    still, pan = run(), run(shift=np.array([9.0, -5.0]))                      # a pan far beyond the match radius
    assert len(pan) == 2
    for a, b in zip(still, pan):
        k = np.arange(len(b.frames))
        cam = np.outer(b.frames + 1, [9.0, -5.0])
        assert a.frames[0] == b.frames[0] and np.abs(b.xy - cam - a.xy[k]).max() < 1e-6


def test_only_confirmed_tracks_are_reported_and_large_objects_use_their_box():
    trk = Mot2D(Mot2DConfig(fps=30.0, width=W))
    shown = []
    for f in range(90):
        a = np.array([100.0 + 2.0 * f, 100.0])                               # small target, the judge accepts it
        b = np.array([600.0 - 2.0 * f, 300.0])                               # persistent clutter, never accepted
        c = np.array([400.0 + 1.0 * f, 450.0])                               # large aircraft: two parts are detected
        box = (c[0] - 80, c[1] - 30, 160.0, 60.0)
        rows = [(*a, 0.8, 6.0, 6.0, a[0] - 3, a[1] - 3, 6.0, 6.0), (*b, 0.9, 6.0, 6.0, b[0] - 3, b[1] - 3, 6.0, 6.0),
                (c[0] - 60, c[1] - 10, 0.7, 20.0, 10.0, *box), (c[0] + 50, c[1] + 5, 0.9, 12.0, 8.0, *box)]
        trk.step(merge_contained(rows))
        shown.append([a + 1.0, c + (20.0, 5.0)] if f >= 40 else [])           # the judge is late, as the 3D tracker is
    assert len(trk.finalize()) == 3
    out = trk.finalize(shown)
    assert len(out) == 2 and all(t.frames[0] == 0 for t in out)              # back-filled to the first detection
    small, big = sorted(out, key=lambda t: t.wh[0, 0])
    assert not small.large and np.allclose(small.wh, 6.0) and abs(small.xy[30, 0] - 160.0) < 0.5
    assert big.large and np.allclose(big.wh, (160.0, 60.0)) and np.abs(big.xy[30] - (430.0, 450.0)).max() < 0.5


def _out(tid, f0, xy, wh):
    from dronetrack.mot2d import Track2DOut
    n = len(xy)
    return Track2DOut(tid, np.arange(f0, f0 + n), np.asarray(xy, float), np.tile(np.asarray(wh, float), (n, 1)), 0.8, np.ones(n, bool), True)


def test_moving_content_is_kept_and_cut_to_where_it_moves():
    import cv2
    from dronetrack.boxes import track_motion
    rng = np.random.default_rng(1)
    tex = lambda h, w: cv2.GaussianBlur(rng.uniform(0, 255, (h, w)).astype(np.float32), (0, 0), 1.5)
    scene, craft = tex(700, 1300), tex(40, 80)
    frames, pos = [], []
    for f in range(90):
        im = scene[100:100 + H, 100 + 2 * f:100 + 2 * f + W].copy()            # the camera pans 2 px a frame
        x = 300 - 2 * f if f < 20 else 260 + 3 * (f - 20)                      # the aircraft stands on the ground, then flies
        im[200:240, x:x + 80] = craft
        frames.append(im.astype(np.uint8)); pos.append((x + 40.0, 220.0))
    trk = Mot2D(Mot2DConfig(fps=30.0, width=W))
    on_craft = _out(1, 0, pos, (80, 40))
    on_scene = _out(2, 0, [(700.0 - 2 * f + 5 * np.sin(f), 400.0) for f in range(90)], (80, 40))   # a wobbling box on scenery
    point = _out(3, 0, [(500.0 + f, 100.0) for f in range(90)], (6, 6))
    mo = track_motion(frames, [on_craft, on_scene, point], 16.0 * trk.k)
    assert trk.moving_part(on_scene, mo[2]) is None and trk.moving_part(point, mo[3]) is None
    part = trk.moving_part(on_craft, mo[1])
    assert part is not None and 5 <= part.frames[0] <= 22 and part.frames[-1] >= 85   # the still stretch is cut (half a window early)


def test_parts_that_move_together_become_one_track():
    trk = Mot2D(Mot2DConfig(fps=30.0, width=W))
    nose = _out(1, 0, [(100.0 + 3 * f, 200.0) for f in range(60)], (60, 30))
    tail = _out(2, 10, [(160.0 + 3 * f, 205.0) for f in range(10, 80)], (50, 20))  # touches the nose, same speed
    other = _out(3, 0, [(100.0 + 5 * f, 215.0) for f in range(60)], (60, 30))      # starts on it and flies away
    out = trk.merge_comoving([nose, tail, other])
    assert [t.id for t in out] == [1, 3]
    one = out[0]
    assert one.frames[0] == 0 and one.frames[-1] == 79 and np.allclose(one.wh[30], (115.0, 30.0))
    assert np.allclose(one.xy[30], (100.0 + 90 - 30 + 57.5, 200.0))
