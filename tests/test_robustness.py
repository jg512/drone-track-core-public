"""Robustness tests: wind sway, hovering drones kept by cueing, turret hand-off, skyline, alarm levels."""
import numpy as np, cv2
import dronetrack as dt
from dronetrack.demo import load_sim, gt_at


def scene(rng, H=360, W=640):
    """static outdoor-like scene: textured lower half (buildings / trees), smooth sky"""
    g = np.full((H, W), 170, np.float32); g[:40] += np.linspace(10, 0, 40)[:, None]
    tex = cv2.GaussianBlur(rng.uniform(0, 255, (H, W)).astype(np.float32), (0, 0), 2)
    g[H // 2:] = 60 + 0.5 * tex[H // 2:]
    return g


def test_sway_compensation_recovers_shift():
    rng = np.random.default_rng(0); big = scene(rng, 480, 800)
    K = np.array([[600, 0, 320], [0, 600, 180], [0, 0, 1.0]]); cam = dt.Camera(0, K, np.eye(3), np.zeros(3), 640, 360)
    ref = big[60:420, 80:720].astype(np.uint8)
    pc = dt.PointingCompensator(cam, ref, n_commission=5)
    for _ in range(6): pc.update(ref)
    swayed = big[60 + 12:420 + 12, 80 - 20:720 - 20].astype(np.uint8)    # camera tilted / panned by (-20, +12) px
    sh = pc.update(swayed)
    assert abs(sh[0] - 20) < 2 and abs(sh[1] + 12) < 2, sh


def test_cueing_keeps_a_hovering_drone():
    """A drone that stops moving vanishes from the motion map; the tracker cue keeps proposing it."""
    rng = np.random.default_rng(1); bg = scene(rng)
    det = dt.CameraDetector(1.0, stabilize=False); found_cued = found_plain = 0
    det_plain = dt.CameraDetector(1.0, stabilize=False, cued=False)
    for f in range(40):
        g = bg.copy(); x = 200 + (3 * f if f < 20 else 60); y = 100      # moves for 20 frames, then hovers
        cv2.circle(g, (x, y), 3, 70, -1)
        g = np.clip(g + rng.normal(0, 1.0, g.shape), 0, 255).astype(np.uint8)
        pts, sc, cued = det(g, rois=[(x, y, 15, 15, True)] if f >= 20 else [])     # 3D track says: hovering
        p2, _, _ = det_plain(g)
        if f >= 30:
            found_cued += bool(len(pts)) and np.min(np.hypot(pts[:, 0] - x, pts[:, 1] - y)) < 4
            found_plain += bool(len(p2)) and np.min(np.hypot(p2[:, 0] - x, p2[:, 1] - y)) < 4
    assert found_cued >= 8 and found_plain <= 2, (found_cued, found_plain)


def test_turret_holds_a_cued_target_while_the_background_moves():
    rng = np.random.default_rng(2); big = scene(rng, 700, 1200)
    tt = dt.TurretTracker(); kept = 0
    for f in range(60):
        ox = 100 + 4 * f; frame = big[100:460, ox:ox + 640].copy()         # turret pans: background slides left
        tx, ty = 320 + 15 * np.sin(f / 10), 150 + 5 * np.cos(f / 7)        # drone stays near the centre
        cv2.circle(frame, (int(tx), int(ty)), 4, 40, -1); cv2.line(frame, (int(tx) - 7, int(ty)), (int(tx) + 7, int(ty)), 40, 1)
        img = cv2.cvtColor(frame.astype(np.uint8), cv2.COLOR_GRAY2BGR)
        if f == 0:
            tt.cue(img, (tx - 8, ty - 8, 16, 16)); continue
        box, ok = tt.update(img)
        if box is not None and abs(box[0] + box[2] / 2 - tx) < 8 and abs(box[1] + box[3] / 2 - ty) < 8: kept += 1
    assert kept >= 55, kept


def test_skyline_finds_the_sky_edge():
    rng = np.random.default_rng(3); g = scene(rng).astype(np.uint8)
    rows = dt.skyline(g)
    assert np.all(np.abs(rows - 180) < 15), (rows.min(), rows.max())


def test_alarm_levels_on_simulation():
    """Drones reach DRONE, birds don't (simulation: evidence from detector scores only)."""
    cams, ev, gt = load_sim()
    trk = dt.make_tracker(cams, p_detect=0.9, clutter_per_frame=2.0, sigma_px=1.0, sigma_t=0.003)
    am = dt.AlarmManager(trk, models=None); am.score_only = True
    levels = {}; nxt = 1.0
    for cid, t, d, s in ev:
        trk.update(cid, t, d, s)
        while t >= nxt:
            G, B = gt_at(gt, nxt), gt_at(gt, nxt, birds=True)
            for a in am.update(nxt):
                if a.get('pos') is None: continue
                dd, db = np.min(np.linalg.norm(G - a['pos'], axis=1)), np.min(np.linalg.norm(B - a['pos'], axis=1))
                kind = 'drone' if dd < db and dd < 3 else 'bird' if db < 3 else None
                if kind: levels.setdefault(kind, set()).add(a['tier'])
            nxt += 0.5
    assert 'DRONE' in levels.get('drone', set())
    assert 'DRONE' not in levels.get('bird', set())


def test_tracker2d_hands_over_id_after_a_gap():
    trk = dt.Tracker2D(); ids = set()
    for f in range(120):
        if 40 <= f < 70: trk.update(f / 30, np.zeros((0, 2))); continue      # 1 s without detections
        trk.update(f / 30, np.array([[100 + 3 * f, 200.0]]))
        ids |= {o['id'] for o in trk.outputs()}
    assert len(ids) == 1, ids


def test_turret_reacquires_with_a_deep_checker():
    """CSRT is cued slightly wrong (on empty sky next to the drone) and happily holds that patch. A checker that
    keeps seeing the drone elsewhere makes the turret re-acquire it after a few unsupported checks."""
    from dronetrack import TurretTracker
    rng = np.random.default_rng(3)
    bg = (rng.normal(120, 6, (360, 640))).astype(np.uint8)
    bg = cv2.GaussianBlur(bg, (0, 0), 2)
    target = (400, 180)
    checker = lambda fr: np.array([[target[0], target[1], 12, 12, 0.9]])
    t = TurretTracker(checker=checker, check_every=5, check_miss=3)
    for f in range(40):
        fr = bg.copy(); cv2.circle(fr, target, 5, 30, -1)
        fr = cv2.cvtColor(fr, cv2.COLOR_GRAY2BGR)
        if f == 0: t.cue(fr, (200, 100, 14, 14))          # wrong cue: 200 px off
        else: box, ok = t.update(fr)
    cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
    assert abs(cx - target[0]) < 10 and abs(cy - target[1]) < 10


def test_operator_confirmation_preserves_bearing_only_status():
    from dronetrack.tracker import Track3D, Hyp
    cam = dt.Camera(0, np.array([[500., 0, 320], [0, 500., 240], [0, 0, 1]]),
                    np.eye(3), np.array([0., 0., 1.5]), 640, 480)
    trk = dt.make_tracker([cam])
    tr = Track3D([Hyp(np.array([0., 10., 0., 0., 0., 0.]), np.eye(6))], t=0., confirmed=True)
    tr.last_hit_cam = {0: 0.}
    trk.tracks = [tr]
    am = dt.AlarmManager(trk, models=None)
    assert am.update(0.)[0]['tier'] == 'ground_object'
    am.operator_feedback(tr.id, 'drone', 0.)
    alert = am.update(0.)[0]
    assert alert['tier'] == 'DRONE_single' and alert['pos'] is None
    assert not tr.range_observable


def test_auto_moving_latch_unlatch_and_skyline_remeasured():
    """A fixed camera that pans for a while: the detector switches to the moving-camera mode, the commissioned
    skyline is not used meanwhile, and once the camera is still again the skyline is measured anew."""
    import cv2
    import dronetrack as dt
    rng = np.random.default_rng(0); H, W = 360, 640
    sky = cv2.GaussianBlur(rng.normal(190, 25, (H + 200, W + 800)).astype(np.float32), (0, 0), 6)
    ground = cv2.GaussianBlur(rng.normal(70, 30, (H + 200, W + 800)).astype(np.float32), (0, 0), 2)
    base = np.where(np.arange(H + 200)[:, None] < 300, sky, ground).clip(0, 255).astype(np.uint8)
    p = dt.Pipeline.single_camera(W, H); det = p.detectors[0]
    ox, log = 0, []
    for f in range(260):
        if 20 <= f < 100: ox += 3
        oy = 0 if f < 100 else 40                       # pans right, then rests tilted up by 40 px
        p.process(0, f / 30, cv2.cvtColor(base[100 + oy:100 + oy + H, 100 + ox:100 + ox + W].copy(), cv2.COLOR_GRAY2BGR))
        log.append((det.moving, 0 in p.alarm.skyline_off, float(np.median(p.alarm.skyline[0]))))
    assert not log[10][0] and log[50][0] and log[50][1]         # still -> moving, skyline rule off
    assert not log[259][0] and not log[259][1]                  # still again, skyline rule back
    assert abs((log[10][2] - log[259][2]) - 40) <= 4            # and measured anew (horizon 40 px higher)
    assert p.camera_modes()[0]['moving'] is False


def test_auto_moving_mode_depends_on_deployment():
    """One camera: auto_moving switches the mode. Several calibrated cameras: it only reports (calibration suspect)."""
    import dronetrack as dt
    from dronetrack.camera import look_at
    one = dt.Pipeline.single_camera(640, 360)
    assert one.detectors[0].report_only is False and one.detectors[0]._probe
    K = np.array([[500.0, 0, 320], [0, 500.0, 180], [0, 0, 1]])
    cams = [dt.Camera(i, K, look_at(np.array(C, float), np.array([0.0, 50, 20])), np.array(C, float), 640, 360)
            for i, C in enumerate([(-20, 0, 2), (20, 0, 2)])]
    two = dt.Pipeline(cams)
    assert all(d.report_only for d in two.detectors.values())
    assert all(m['moving'] is False and m['moving_suspect'] is False for m in two.camera_modes().values())


def test_a_camera_that_lost_the_object_adds_no_more_evidence():
    """The sequential evidence counts each view's latest second once. A view without new observations since the
    previous evaluation must not be scored again (it used to add its last window every half second for as long as
    the other cameras kept the track alive)."""
    from dronetrack.tracker import Track3D, Hyp
    K = np.array([[500., 0, 320], [0, 500., 240], [0, 0, 1]])
    cams = [dt.Camera(i, K, np.eye(3), np.array([float(i), 0., 1.5]), 640, 480) for i in (0, 1)]
    trk = dt.make_tracker(cams)
    tr = Track3D([Hyp(np.array([0., 10., 20., 0., 0., 0.]), np.eye(6))], t=0., confirmed=True)
    trk.tracks = [tr]

    class Clf:                                  # view 0 (left half of the image) is neutral, view 1 says "drone"
        def predict_proba(self, X):
            p = 0.5 if X[0, 0] < 240 else 0.8
            return np.array([[1 - p, p]])

    am = dt.AlarmManager(trk, models=None, win_clf=Clf(), feature_fn=lambda d: np.array([np.mean([q[0] for q in d['xy']])]))
    tr.view_hist = {0: [], 1: []}
    S = []
    for k in range(1, 181):                     # 6 s at 30 Hz; camera 1 loses the object after 2 s
        t = k / 30
        tr.view_hist[0].append((t, 100., 100., 0.9, None)); tr.last_hit_cam[0] = t
        if t <= 2.0:
            tr.view_hist[1].append((t, 400., 100., 0.9, None)); tr.last_hit_cam[1] = t
        if k % 15 == 0:
            am.update(t)
            S.append(am.state[tr.id].get('S', 0.0))
    assert S[3] > 1.0                           # both views counted while both see it (t = 2.0 s)
    assert S[-1] == S[3]                        # nothing added after camera 1 lost it
    assert S[-1] < am.cfg.watch_a
