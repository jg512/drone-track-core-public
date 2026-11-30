"""Build the small synthetic test data shipped with the repo (everything here is generated, no third-party data).

data/sim_4cam.npz   4 simulated cameras on a ring, 3 drones + 2 birds, 30 s: camera models, per-frame
                    detections (with noise, misses and clutter) and ground-truth trajectories
data/sky_clip.mp4   8 s, 640x360, 25 fps: grey sky with drifting cloud texture, a tree line that sways in the
                    wind, two small drones and one flapping bird; ground truth in data/sky_clip_gt.csv
Run:  python scripts/make_synthetic_data.py
"""
import sys, json, csv
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from dronetrack.sim import Scenario

out = ROOT / 'dronetrack' / 'data'; out.mkdir(exist_ok=True)

# ---------------------------------------------------------------- multi-camera detections
scn = Scenario(n_cams=4, n_drones=3, n_birds=2, T=30.0, seed=7)
ev = list(scn.frames())
cams = [dict(id=c.id, K=c.K, R=c.R, C=c.C, w=c.w, h=c.h, time_offset=c.time_offset) for c in scn.cams]
np.savez_compressed(out / 'sim_4cam.npz',
                    cams=json.dumps([{k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in c.items()} for c in cams]),
                    ev_cam=np.array([e[0] for e in ev]), ev_t=np.array([e[1] for e in ev]),
                    ev_det=np.array([e[2] for e in ev], dtype=object), ev_score=np.array([e[3] for e in ev], dtype=object),
                    gt_t=np.arange(0, 30.0, scn.gt_dt), gt_drones=np.array(scn.drones), gt_birds=np.array(scn.birds))

# ---------------------------------------------------------------- synthetic sky clip
W, H, FPS, N = 640, 360, 25, 200
rng = np.random.default_rng(3)
clouds = cv2.GaussianBlur(rng.normal(0, 1, (H, W * 2)).astype(np.float32), (0, 0), 25)
clouds = (clouds - clouds.min()) / (clouds.max() - clouds.min())
tree_x = np.arange(W)
tree_top = (H * 0.78 + 12 * np.sin(tree_x / 23.0) + 8 * np.sin(tree_x / 7.0)).astype(np.float32)


def sprite(s, arms=True):
    k = int(s * 3) | 1; m = np.zeros((k, k), np.float32); c = k // 2
    cv2.circle(m, (c, c), max(1, int(s * 0.35)), 1.0, -1, cv2.LINE_AA)
    if arms:
        for a in (45, 135, 225, 315):
            e = (int(c + np.cos(np.radians(a)) * s * 0.8), int(c + np.sin(np.radians(a)) * s * 0.8))
            cv2.line(m, (c, c), e, 1.0, 1, cv2.LINE_AA); cv2.circle(m, e, max(1, int(s * 0.2)), 1.0, -1, cv2.LINE_AA)
    return cv2.GaussianBlur(m, (0, 0), 0.7)


objs = [dict(kind='drone', p=np.array([80.0, 90.0]), v=np.array([2.2, 0.4]), s=7, c=-55),
        dict(kind='drone', p=np.array([560.0, 150.0]), v=np.array([-1.4, -0.3]), s=5, c=-45),
        dict(kind='bird', p=np.array([40.0, 200.0]), v=np.array([3.5, -0.6]), s=6, c=-50)]
vw = cv2.VideoWriter(str(out / 'sky_clip.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), FPS, (W, H))
rows = []
for f in range(N):
    sh = int(f * 0.6) % W
    g = (150 + 45 * clouds[:, sh:sh + W]).astype(np.float32)
    g += np.linspace(25, -10, H)[:, None]
    sway = 3.0 * np.sin(2 * np.pi * 0.7 * f / FPS)
    top = tree_top + sway * np.sin(tree_x / 15.0)
    yy = np.arange(H)[:, None]
    g = np.where(yy > top[None, :], 55 + 15 * np.sin(tree_x[None, :] / 3.0 + f * 0.3) * (yy > top[None, :] + 4), g)
    for i, o in enumerate(objs):
        o['p'] = o['p'] + o['v'] + (rng.normal(0, 0.15, 2) if o['kind'] == 'drone' else [0, 0.8 * np.sin(f / 3.0)])
        s = o['s'] if o['kind'] == 'drone' else o['s'] * (0.6 + 0.4 * abs(np.sin(f * 0.9)))     # wing beat
        sp = sprite(s, arms=o['kind'] == 'drone'); h = sp.shape[0]
        x0, y0 = int(o['p'][0]) - h // 2, int(o['p'][1]) - h // 2
        if 0 <= x0 and x0 + h < W and 0 <= y0 and y0 + h < H:
            g[y0:y0 + h, x0:x0 + h] += sp * o['c']
            rows.append((f, i, o['kind'], round(float(o['p'][0]), 1), round(float(o['p'][1]), 1)))
    g += rng.normal(0, 1.5, g.shape)
    vw.write(cv2.cvtColor(np.clip(g, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR))
vw.release()
with open(out / 'sky_clip_gt.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['frame', 'object', 'kind', 'x', 'y']); w.writerows(rows)
print('wrote', sorted(p.name for p in out.iterdir()))
