"""Builds notebooks/01_quickstart.ipynb from the cells below and runs it so the outputs are stored."""
import nbformat as nbf
from nbclient import NotebookClient
from pathlib import Path
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s)); code = lambda s: C.append(nbf.v4.new_code_cell(s))
md("""# dronetrack quickstart

This notebook first runs the whole pipeline in five lines, then walks through the three parts of the library on the small synthetic data in `dronetrack/data/`:

1. finding drone candidates in one camera,
2. combining several cameras into 3D tracks,
3. deciding what a track is (drone, bird, ball, person ...).

Everything runs on a laptop CPU in well under a minute.""")
code("""import sys; sys.path.insert(0, '..')
import numpy as np, cv2, matplotlib.pyplot as plt
import dronetrack as dt
from dronetrack.demo import DATA, load_sim, gt_at, load_clip_gt
print('dronetrack', dt.__version__)""")
md("""## 0. The short way: `Pipeline`

`dt.Pipeline` wires every part together. Frames in, objects with an ID and a level out. With a single uncalibrated
camera you get directions only; with two or more calibrated cameras you also get position, height and speed in
metres. The rest of the notebook opens the box and shows each part on its own.""")
code("""cap = cv2.VideoCapture(str(DATA / 'sky_clip.mp4')); W, H, fps = int(cap.get(3)), int(cap.get(4)), cap.get(5)
pipe = dt.Pipeline.single_camera(W, H)
for f in range(150):
    ok, frame = cap.read(); pipe.process(0, f / fps, frame)
for o in pipe.objects():
    print('ID', o['id'], 'level', o['level'], 'pixel', np.round(o['per_camera'][0]['pixel'] or [0, 0]))""")
md("""## 1. One camera: candidates and the small CNN

`sky_clip.mp4` is a generated clip: a cloudy sky, a tree line that moves in the wind, two small drones and a
bird. The detector looks for things that are both *moving* and *small with contrast*, then a 140 KB CNN scores
each candidate on a short stack of frames.""")
code("""gt = load_clip_gt(); cap = cv2.VideoCapture(str(DATA / 'sky_clip.mp4'))
det = dt.CameraDetector(480 / 640)
for f in range(120):
    ok, frame = cap.read(); pts, scores, cued = det(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
plt.figure(figsize=(9, 5)); plt.imshow(img)
for (x, y), s in zip(pts, scores):
    plt.gca().add_patch(plt.Rectangle((x - 10, y - 10), 20, 20, fill=False, color='red'))
    plt.text(x + 12, y, f'{s:.2f}', color='red')
for _, kind, x, y in gt[119]: plt.text(x - 10, y + 22, kind, color='blue')
plt.axis('off'); plt.title('red: detections with CNN score, blue: ground truth'); plt.show()""")
md("""The swaying tree line produces no detections: large blobs get their own small budget, places that move
all the time need a stronger signal, and candidates are ranked against their local background.

## 2. Several cameras: 3D tracks

`sim_4cam.npz` holds simulated detections from four cameras around a site (3 drones, 2 birds, misses and
clutter included). Frames arrive from each camera at its own rate; the tracker never needs synchronised frames.
Birds are tracked too; telling them apart is the classifier's job (part 3), not the tracker's.""")
code("""cams, events, gtsim = load_sim()
trk = dt.make_tracker(cams, p_detect=0.9, clutter_per_frame=2.0, sigma_px=1.0, sigma_t=0.003)
err = []
for cid, t, d, s in events:
    trk.update(cid, t, d, s)
out = trk.outputs(observable_only=True)
Gd, Gb = gt_at(gtsim, trk.t), gt_at(gtsim, trk.t, birds=True)
for o in out:
    ed, eb = np.min(np.linalg.norm(Gd - o['pos'], axis=1)), np.min(np.linalg.norm(Gb - o['pos'], axis=1))
    what = f'drone, error {ed:.2f} m' if ed < eb else f'bird, error {eb:.2f} m'
    print(f"track {o['id']:3d}  pos {np.round(o['pos'], 1)}  speed {o['speed_mps']:.1f} m/s  "
          f"+-{o['pos_sigma_m']:.2f} m  truth: {what}  seen by {o['seen_by']}")""")
code("""from dronetrack.metrics import evaluate
trk = dt.make_tracker(cams, p_detect=0.9, clutter_per_frame=2.0, sigma_px=1.0, sigma_t=0.003)
frames, nxt = [], 2.0
for cid, t, d, s in events:
    trk.update(cid, t, d, s)
    while t >= nxt:
        o = [x for x in trk.outputs(observable_only=True) if x['drone_logodds'] > 0]
        Gt = gt_at(gtsim, nxt)
        frames.append((list(range(len(Gt))), Gt, [x['id'] for x in o], np.array([x['pos'] for x in o]).reshape(-1, 3)))
        nxt += 0.2
e = evaluate(frames, dist_thr=1.0)
print({k: round(v, 3) if isinstance(v, float) else v for k, v in e.items() if k in ('IDF1', 'MOTA', 'IDSW', 'MedErr', 'FP', 'FN')})""")
md("""## 3. What is it? Physics checks

Before the learned classifier gets a say, simple physics removes common look-alikes. A thrown ball follows a
free-fall arc, a person stays below 3 m, a drone that has hovered is protected from being relabelled.""")
code("""G = 9.81; nc = dt.NuisanceClassifier(ground_z=0.0)
p, v = np.array([0, 0, 1.5]), np.array([4.0, 0, 14.0])
for i in range(25):
    lab, why, _ = nc.update('ball', i * 0.1, p, v, np.eye(3) * 0.04); v = v + np.array([0, 0, -G]) * 0.1; p = p + v * 0.1
print('ball   ->', lab, '|', why)
for i in range(50):
    lab, why, _ = nc.update('walker', i * 0.1, np.array([1.4 * i * 0.1, 0, 1.0]), np.array([1.4, 0, 0]), np.eye(3) * 0.04)
print('walker ->', lab, '|', why)""")
md("""## 4. Single-camera areas: the image-plane tracker

Where only one camera sees the targets, identities are kept in pixels rather than in 3D. Two targets that cross
keep their IDs:""")
code("""trk2 = dt.Tracker2D(); seen = {}
for f in range(90):
    a = (100 + 4 * f, 200 + 0.5 * f); b = (460 - 4 * f, 200 + 0.2 * f)
    trk2.update(f / 30, np.array([a, b]))
    for o in trk2.outputs():
        seen.setdefault(o['id'], []).append(o['pos'].copy())
plt.figure(figsize=(7, 3))
for k, v in seen.items(): v = np.array(v); plt.plot(v[:, 0], v[:, 1], label=f'track {k}')
plt.legend(); plt.gca().invert_yaxis(); plt.title('two crossing targets, two IDs'); plt.show()""")
md("""## Where to go next

* `02_detector_explained.ipynb`: look inside the detector and change its settings.
* `03_tracking_and_alarms.ipynb`: tracks, features and how evidence adds up to an alarm.
* `04_retrain_cnn.ipynb` and `05_retrain_classifier.ipynb`: retrain the two learned parts on your own video.
* `06_end_to_end_pipeline.ipynb`: the whole system on a real 4-camera flight with GPS ground truth.
* `docs/beginners-guide.md` explains every step in plain words; `docs/results.md` and `docs/limits.md` say how well
  it works and where it does not.""")
nb['cells'] = C
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
p = Path(__file__).resolve().parents[1] / 'notebooks' / '01_quickstart.ipynb'
NotebookClient(nb, timeout=300, kernel_name='python3', resources={'metadata': {'path': str(p.parent)}}).execute()
nbf.write(nb, p); print('wrote', p)
