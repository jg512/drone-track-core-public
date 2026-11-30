import numpy as np, cv2
from dronetrack import CameraDetector
from dronetrack.demo import DATA, load_clip_gt


def test_detector_finds_drones_and_ignores_swaying_trees():
    gt = load_clip_gt(); cap = cv2.VideoCapture(str(DATA / 'sky_clip.mp4')); det = CameraDetector(480 / 640)
    hits, other, f = [], [], 0
    while True:
        ok, im = cap.read()
        if not ok: break
        pts, sc, _ = det(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
        if f >= 10:
            G = [g for g in gt.get(f, []) if g[1] == 'drone']
            for _, _, x, y in G:
                hits.append(bool(len(pts)) and float(np.min(np.hypot(pts[:, 0] - x, pts[:, 1] - y))) < 8)
            allg = np.array([[g[2], g[3]] for g in gt.get(f, [])]).reshape(-1, 2)
            other.append(sum(1 for p in pts if not len(allg) or np.min(np.hypot(allg[:, 0] - p[0], allg[:, 1] - p[1])) >= 8))
        f += 1
    assert np.mean(hits) > 0.9
    assert np.mean(other) < 0.3          # the moving tree line must not produce detections


def test_moving_camera_mode_runs():
    det = CameraDetector(0.5, moving_camera=True); rng = np.random.default_rng(0)
    base = cv2.GaussianBlur(rng.uniform(0, 255, (700, 1100)).astype(np.float32), (0, 0), 3).astype(np.uint8)
    for f in range(12):
        det(np.ascontiguousarray(base[50 + f:590 + f, 50 + 3 * f:1010 + 3 * f]))
    sh = det.gen.diff.stab.last_shift / det.s                     # stabiliser works at processing scale
    assert abs(sh[0] + 3) < 0.5 and abs(sh[1] + 1) < 0.5, sh     # camera pans right/down -> image moves left/up
