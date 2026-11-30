"""Builds and runs notebooks 02-06 (outputs are stored, so they can be read on GitHub without running them).
usage: python scripts/build_notebooks.py [02 03 ...]"""
import sys
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
SETUP = """import json, csv, numpy as np, cv2, matplotlib.pyplot as plt
from pathlib import Path
import dronetrack as dt
from dronetrack.demo import DATA, load_clip_gt
ETH = Path('../examples/eth_clip')
plt.rcParams['figure.dpi'] = 90"""
ETH_LOAD = """def load_eth():
    d = json.load(open(ETH / 'cameras.json'))
    cams = [dt.Camera(c['id'], np.array(c['K']), np.array(c['R']), np.array(c['C']), c['width'], c['height'], dist=c['dist'])
            for c in d['cameras']]
    frames = {c.id: list(csv.DictReader(open(ETH / f'cam{c.id}_frames.csv'))) for c in cams}
    truth = np.loadtxt(ETH / 'drone_truth.csv', delimiter=',', skiprows=1)
    return d, cams, frames, truth

def eth_stream(cams, frames):
    \"\"\"All frames of all cameras in time order: (camera id, time, frame index, image).\"\"\"
    caps = {c.id: cv2.VideoCapture(str(ETH / f'cam{c.id}.mp4')) for c in cams}
    for t, i, k in sorted((float(r['t_s']), i, k) for i, rows in frames.items() for k, r in enumerate(rows)):
        ok, im = caps[i].read()
        if ok: yield i, t, k, im

def eth_pixel_truth(frames, i):
    \"\"\"{frame: [(x, y)]} drone position in camera i, for training.\"\"\"
    return {k: [(float(r['drone_x_px']), float(r['drone_y_px']))] for k, r in enumerate(frames[i]) if r['drone_x_px']}"""
NB = {}


def nb(key, title, cells):
    NB[key] = (title, cells)


# ---------------------------------------------------------------------------------------------------- 02
nb('02_detector_explained', 'Inside the detector', [
('md', """# Inside the detector

The detector turns every camera frame into a short list of candidates. This notebook shows each intermediate step on
the bundled test clip and lets you change the settings.

Steps (see the [beginner's guide](../docs/beginners-guide.md)):
1. **motion**: how much each pixel changed compared with 2 and 4 frames ago;
2. **contrast**: how much each pixel stands out as a small dark or bright spot;
3. **score** = motion × contrast, thresholded into blobs: the candidates;
4. **CNN**: a score per candidate from a 24×24 crop of three frames."""),
('code', SETUP),
('code', """cap = cv2.VideoCapture(str(DATA / 'sky_clip.mp4'))
det = dt.CameraDetector(480 / 640, cued=False)
det.keep_crops = True                       # keep every candidate crop so we can look at them
for f in range(120):
    ok, frame = cap.read()
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    pts, scores, _ = det(grey)
g = det.gen
fig, ax = plt.subplots(2, 2, figsize=(12, 7))
ax[0, 0].imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)); ax[0, 0].set_title('camera frame')
ax[0, 1].imshow(g.diff.last_map, cmap='magma'); ax[0, 1].set_title('1. motion')
ax[1, 0].imshow(g.lcm.last_map, cmap='magma'); ax[1, 0].set_title('2. contrast (small spots)')
ax[1, 1].imshow(g.last_map, cmap='magma'); ax[1, 1].set_title('3. motion × contrast')
for a in ax.ravel(): a.axis('off')
plt.tight_layout(); plt.show()
print(f'{det.last["n_candidates"]} candidates, {len(pts)} kept by the CNN')"""),
('md', """The swaying tree line is bright in the motion map but not in the product: it is not a *small* spot. The drones
light up in both.

## What the CNN sees

Each candidate becomes a 24×24 crop of the current frame, the frames 2 and 4 steps earlier, and the two differences.
Below: the current-frame channel of each candidate with its CNN score."""),
('code', """A = det.last_all
order = np.argsort(-A['p'])[:16]
fig, ax = plt.subplots(2, 8, figsize=(14, 4))
for a, i in zip(ax.ravel(), order):
    a.imshow(A['crops'][i, 0], cmap='gray', vmin=0, vmax=255); a.set_title(f"{A['p'][i]:.2f}", fontsize=10); a.axis('off')
plt.suptitle('candidate crops, highest CNN score first'); plt.show()"""),
('md', """## The same steps on real footage, zoomed in on the drone

Camera 2 of the real ETH flight, at about 120 m from the drone. Top row: the whole image for each map. Bottom row: a
60×60 pixel window around the drone (from the GPS ground truth), so the 3–4 pixel drone is visible.

* **motion** fires on everything that changes: the drone, but also clouds drifting and leaves;
* **contrast** fires on every small dark or bright spot: the drone, but also tree tops, posts, dirt on the lens;
* **motion × contrast** is high only where both are: a small spot that moves. That is the drone;
* **threshold**: each pixel must beat its neighbourhood's own noise level by `k` standard deviations (CFAR), so a
  busy part of the image needs a stronger response than calm sky."""),
('code', """from dronetrack.detect import _cfar
CAM = 2
d = json.load(open(ETH / 'cameras.json'))
rows = list(csv.DictReader(open(ETH / f'cam{CAM}_frames.csv')))
cap = cv2.VideoCapture(str(ETH / f'cam{CAM}.mp4'))
det = dt.CameraDetector(480 / 960, cued=False)
target = 150                                   # 10 s into the clip
for f in range(target + 1):
    ok, frame = cap.read(); pts, scores, _ = det(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
g = det.gen; s = 480 / 960                     # maps are at 480 px
mx, my = float(rows[target]['drone_x_px']) * s, float(rows[target]['drone_y_px']) * s
maps = [('frame', cv2.cvtColor(cv2.resize(frame, (480, 270)), cv2.COLOR_BGR2RGB), None),
        ('1. motion', g.diff.last_map, 'magma'), ('2. contrast', g.lcm.last_map, 'magma'),
        ('3. motion × contrast', g.last_map, 'magma'),
        ('4. above threshold', (g.last_map > np.maximum(_cfar(g.last_map, g.k), 3.0)).astype(float), 'gray')]
fig, ax = plt.subplots(2, 5, figsize=(17, 6))
x0, y0 = int(mx) - 15, int(my) - 15
for j, (name, m, cmap) in enumerate(maps):
    ax[0, j].imshow(m, cmap=cmap); ax[0, j].set_title(name)
    ax[0, j].add_patch(plt.Rectangle((x0, y0), 30, 30, fill=False, ec='cyan', lw=1.5))
    z = m[max(y0, 0):y0 + 30, max(x0, 0):x0 + 30]
    ax[1, j].imshow(z, cmap=cmap, interpolation='nearest'); ax[1, j].set_title('zoom on the drone')
    ax[1, j].plot(mx - max(x0, 0), my - max(y0, 0), 'c+', ms=14)
for a in ax.ravel(): a.axis('off')
plt.tight_layout(); plt.show()
print(f'{det.last["n_candidates"]} candidates in this frame, {len(pts)} kept by the CNN;',
      'drone among them:', bool(len(pts)) and np.min(np.hypot(pts[:, 0] / 2 - mx, pts[:, 1] / 2 - my)) < 6)"""),
('md', """## Why multiply? Counting false peaks

For each map we count the local maxima that beat the threshold and are NOT the drone, and the drone's rank among
all peaks (1 = strongest thing in the image). One map alone either misses the drone or drowns it in clutter."""),
('code', """def peaks(m, k=3.5):
    thr = _cfar(m, k)                           # each map against its own local noise
    mx_ = cv2.dilate(m, np.ones((7, 7), np.uint8))
    ys, xs = np.nonzero((m >= mx_) & (m > thr) & (m > 0))
    return xs, ys, m[ys, xs]

def drone_stats(m):
    xs, ys, v = peaks(m)
    near = np.hypot(xs - mx, ys - my) < 5
    rank = int((v > v[near].max()).sum()) + 1 if near.any() else None
    return int((~near).sum()), rank

print(f"{'map':<22}{'false peaks':>12}{'drone rank':>12}")
for name, m, _ in maps[1:4]:
    fp, rank = drone_stats(m.astype(np.float32))
    print(f'{name:<22}{fp:>12}{str(rank):>12}')"""),
('md', """## Over time

For every frame of camera 2: how many above-threshold peaks in each map are stronger than the drone (0 = the drone is
the strongest thing in the image).

On this clip the sky is calm and the cameras are still, so motion alone already ranks the drone first; contrast alone
does not (tree tops and posts are stronger spots). What the product buys here is the clutter count above: about 90
false peaks instead of 830 for motion. On windy scenes with leaves, water or snow (the CDnet results), motion alone
fails too, which is why the detector uses the product."""),
('code', """cap = cv2.VideoCapture(str(ETH / f'cam{CAM}.mp4'))
det = dt.CameraDetector(480 / 960, cued=False); g = det.gen
ahead = {k: [] for k in ('motion', 'contrast', 'product')}; ts = []
for f, r in enumerate(rows):
    ok, frame = cap.read()
    if not ok: break
    det(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    if f % 3 or not r['drone_x_px'] or g.last_map is None or not g.last_map.any(): continue
    x, y = float(r['drone_x_px']) * s, float(r['drone_y_px']) * s
    if not (3 <= x < 477 and 3 <= y < 267): continue
    for k, m in (('motion', g.diff.last_map), ('contrast', g.lcm.last_map), ('product', g.last_map)):
        m = m.astype(np.float32); xs, ys, v = peaks(m)
        vd = m[int(y) - 2:int(y) + 3, int(x) - 2:int(x) + 3].max()
        ahead[k].append(int(((v > vd) & (np.hypot(xs - x, ys - y) >= 5)).sum()))
    ts.append(float(r['t_s']))
fig, ax = plt.subplots(figsize=(12, 3.5))
for k, c in (('motion', '#1f77b4'), ('contrast', '#2ca02c'), ('product', '#d62728')):
    ax.plot(ts, np.array(ahead[k]) + 1, label=k, color=c, lw=1.6 if k == 'product' else 0.9)
ax.set_yscale('log'); ax.set_xlabel('time (s)'); ax.set_ylabel("drone's rank among peaks")
ax.axhline(30, color='k', lw=0.6, ls='--'); ax.text(ts[0], 32, 'candidate budget (30 per frame)', fontsize=8)
ax.legend(); plt.tight_layout(); plt.show()
for k in ahead:
    a = np.array(ahead[k])
    print(f'{k:<9} drone is the strongest peak in {100 * np.mean(a == 0):3.0f}% of frames, in the top 30 in {100 * np.mean(a < 30):3.0f}%')"""),
('md', """## Change the settings

The most useful knobs, all attributes of `det.gen` (the candidate stage) or of the detector itself:

| Setting | Default | Effect |
|---|---|---|
| `det.gen.k` | 3.5 | threshold in local standard deviations: lower finds fainter things and more junk |
| `det.gen.max_n` | 30 | candidates per frame passed to the CNN |
| `det.gen.grid` | 4 | the image is split into grid × grid cells that share the candidate budget |
| `det.threshold` | 0.5 | CNN score needed to keep a detection |

Run the cell below with different values and watch how many candidates survive and how many hit a real drone."""),
('code', """def run(k=3.5, max_n=30, threshold=0.5, frames=150):
    gt = load_clip_gt(); cap = cv2.VideoCapture(str(DATA / 'sky_clip.mp4'))
    d = dt.CameraDetector(480 / 640, cued=False); d.gen.k = k; d.gen.max_n = max_n; d.threshold = threshold
    hit = n = fp = 0
    for f in range(frames):
        ok, im = cap.read(); pts, sc, _ = d(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
        if f < 10: continue
        drones = [(x, y) for _, kind, x, y in gt.get(f, []) if kind == 'drone']
        for x, y in drones:
            n += 1; hit += bool(len(pts)) and np.min(np.hypot(pts[:, 0] - x, pts[:, 1] - y)) < 8
        fp += sum(all(np.hypot(px - x, py - y) >= 8 for x, y in drones) for px, py in pts)
    return hit / n, fp / (frames - 10)

for k in (2.5, 3.5, 5.0):
    r, f = run(k=k)
    print(f'k={k}:  drones found in {100 * r:.0f}% of frames,  {f:.2f} other detections per frame (bird included)')"""),
('md', """Lower `k` finds the drones a little sooner but lets more clutter through; the CNN and, later, the tracker and
classifier clean that up. The shipped value (3.5) was chosen on development data and then frozen.

Next: [03 tracking and alarms](03_tracking_and_alarms.ipynb)."""),
])

# ---------------------------------------------------------------------------------------------------- 03
nb('03_tracking_and_alarms', 'Tracking and alarms', [
('md', """# Tracking and alarms on a real flight

Four cameras, one real drone, GPS ground truth (the ETH clip in `examples/eth_clip`). We feed every frame of every
camera into `dt.Pipeline` and then look at:

1. the 3D track against the ground truth;
2. the features the classifier sees;
3. how the evidence adds up over time (the SPRT behind WATCH / possible drone / DRONE)."""),
('code', SETUP + '\n' + ETH_LOAD),
('code', """d, cams, frames, truth = load_eth()
pipe = dt.Pipeline(cams, ground_z=d['ground_z'])
track_log, evidence = {}, {}
for i, t, k, im in eth_stream(cams, frames):
    pipe.process(i, t, im)
    if i == cams[0].id and k % 5 == 0:
        for o in pipe.objects(t):
            if o['range_observable']:
                track_log.setdefault(o['id'], []).append((t, *o['pos']))
            st = pipe.alarm.state.get(o['id'], {})
            evidence.setdefault(o['id'], []).append((t, st.get('S', 0.0), o['level']))
print('tracks seen:', {k: len(v) for k, v in track_log.items()})"""),
('code', """main = max(track_log, key=lambda k: len(track_log[k])); tr = np.array(track_log[main])
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
ax[0].plot(truth[:, 1], truth[:, 2], 'k-', lw=1, label='GPS truth')
ax[0].plot(tr[:, 1], tr[:, 2], 'r.', ms=3, label=f'track {main}')
for c in cams: ax[0].plot(*c.C[:2], 'g^'); ax[0].text(c.C[0], c.C[1], f' cam{c.id}')
ax[0].set_aspect('equal'); ax[0].legend(); ax[0].set_title('seen from above (metres)')
gt_at = np.array([truth[np.argmin(abs(truth[:, 0] - t)), 1:] for t in tr[:, 0]])
err = np.linalg.norm(tr[:, 1:] - gt_at, axis=1)
ax[1].plot(tr[:, 0], err); ax[1].set_xlabel('time (s)'); ax[1].set_ylabel('position error (m)')
ax[1].set_title(f'median error {np.median(err):.2f} m'); plt.show()"""),
('md', """## What the classifier sees

Every half second, for each camera that sees the track, the alarm stack computes 36 features from the last second
(and the last 3 s) of that view. Here they are for the drone track, from one camera."""),
('code', """from dronetrack.features import features_v3, FEATURE_NAMES_V3
trk = pipe.tracker.tracks[[t.id for t in pipe.tracker.tracks].index(main)] if main in [t.id for t in pipe.tracker.tracks] else None
if trk is not None and trk.__dict__.get('view_hist'):
    cid = max(trk.view_hist, key=lambda c: len(trk.view_hist[c]))
    vh = trk.view_hist[cid]; full = pipe.alarm._hist_dict(vh, cid)
    win = pipe.alarm._hist_dict([h for h in vh if h[0] >= vh[-1][0] - 1.0], cid)
    x = features_v3(win, full)
    for n, v in zip(FEATURE_NAMES_V3, x): print(f'{n:22s} {v:9.3f}')"""),
('md', """## Evidence over time

The running evidence `S` is a sum of log-odds. WATCH needs ln 9 ≈ 2.2 (9:1), an alarm needs ln 99 ≈ 4.6 (99:1).
In this 15 s clip the drone is close to the cameras and flies calmly; how far the evidence gets in 15 s shows how
conservative the alarm is."""),
('code', """plt.figure(figsize=(9, 3.5))
for k, v in evidence.items():
    if len(v) < 10: continue
    v = np.array([(a, b) for a, b, _ in v]); plt.plot(v[:, 0], v[:, 1], label=f'track {k}')
plt.axhline(np.log(9), ls='--', c='orange', label='WATCH (9:1)'); plt.axhline(np.log(99), ls='--', c='red', label='alarm (99:1)')
plt.xlabel('time (s)'); plt.ylabel('evidence S'); plt.legend(); plt.show()
print('final levels:', {o['id']: o['level'] for o in pipe.objects()})"""),
('md', """Next: [04 retrain the CNN](04_retrain_cnn.ipynb)."""),
])

# ---------------------------------------------------------------------------------------------------- 04
nb('04_retrain_cnn', 'Retrain the CNN', [
('md', """# Retrain the CNN on your own video

You need video with the drone's pixel position marked in some frames (any labelling tool works; the format is
`{frame: [(x, y), ...]}`). Video of your site *without* drones is useful too: `paste_drones` adds synthetic drones to
it, so the CNN learns your clutter.

Here: train on three ETH cameras plus the synthetic sky clip, test on the fourth camera, compare with the shipped CNN.
Needs PyTorch: `pip install torch onnx`."""),
('code', SETUP + '\n' + ETH_LOAD),
('code', """d, cams, frames, truth = load_eth()
X, y = [], []
for c in cams[:3]:                                            # cameras 0-2 for training
    Xi, yi = dt.train.mine_crops(ETH / f'cam{c.id}.mp4', eth_pixel_truth(frames, c.id), every=2)
    X.append(Xi); y.append(yi); print(f'cam{c.id}: {len(yi)} crops, {yi.sum()} drone')
Xs, ys = dt.train.mine_crops(DATA / 'sky_clip.mp4', {}, paste_drones=3)   # synthetic drones (the clip's own drones count as clutter here)
X = np.concatenate(X + [Xs]); y = np.concatenate(y + [ys]); print('total', len(y), 'drone', int(y.sum()))"""),
('code', """fig, ax = plt.subplots(2, 8, figsize=(14, 4))
for a, i in zip(ax[0], np.flatnonzero(y == 1)[::max(1, int((y == 1).sum()) // 8)][:8]): a.imshow(X[i, 0], cmap='gray'); a.axis('off')
for a, i in zip(ax[1], np.flatnonzero(y == 0)[::max(1, int((y == 0).sum()) // 8)][:8]): a.imshow(X[i, 0], cmap='gray'); a.axis('off')
ax[0, 0].set_title('drone crops', loc='left'); ax[1, 0].set_title('everything else', loc='left'); plt.show()"""),
('code', """net = dt.train.train_cnn(X, y, out='my_cnn.onnx', epochs=4, start='shipped')"""),
('md', """## Did it help? Test on camera 3, which the new model never saw"""),
('code', """def frame_recall(onnx_path, cam_id):
    truth_px = eth_pixel_truth(frames, cam_id); cap = cv2.VideoCapture(str(ETH / f'cam{cam_id}.mp4'))
    det = dt.CameraDetector(480 / 960, onnx_path, cued=False); hit = n = other = 0; f = 0
    while True:
        ok, im = cap.read()
        if not ok: break
        pts, sc, _ = det(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
        if f in truth_px:
            (x, yy), = truth_px[f]; n += 1
            near = np.hypot(pts[:, 0] - x, pts[:, 1] - yy) < 10 if len(pts) else np.zeros(0, bool)
            hit += bool(near.any()); other += int((~near).sum())
        f += 1
    return hit / max(n, 1), other / max(n, 1)

for name, path in (('shipped CNN', None), ('retrained CNN', 'my_cnn.onnx')):
    r, o = frame_recall(path, cams[3].id)
    print(f'{name:14s}: drone found in {100 * r:.0f}% of frames, {o:.2f} other detections per frame')"""),
('md', """Use it with `dt.CameraDetector(scale, onnx_path='my_cnn.onnx')`. With one short clip the difference is small and
noisy; with a few minutes of your own footage it is worth it. Keep some footage aside for testing, as above.

Next: [05 retrain the classifier](05_retrain_classifier.ipynb)."""),
])

# ---------------------------------------------------------------------------------------------------- 05
nb('05_retrain_classifier', 'Retrain the track classifier', [
('md', """# Retrain the track classifier

The classifier judges whole tracks by how they fly and look over time. To retrain it you need *tracks* with a label
(drone or not). `dt.train.tracks_from_video` detects and links tracks in a video and labels them from your marked
drone positions.

This example uses very little data (the four ETH cameras and the sky clip with pasted drones), so treat the result as
a demonstration of the workflow, not as a better model. The shipped classifier learned from about 2,300 tracks."""),
('code', SETUP + '\n' + ETH_LOAD),
('code', """d, cams, frames, truth = load_eth()
T = []
for c in cams:
    Ti = dt.train.tracks_from_video(ETH / f'cam{c.id}.mp4', eth_pixel_truth(frames, c.id))
    T += Ti; print(f'cam{c.id}: {len(Ti)} tracks, {sum(t["drone"] for t in Ti)} drone')
gt = load_clip_gt()
sky_truth = {f: [(x, y) for _, k, x, y in v if k == 'drone'] for f, v in gt.items()}
for seed in range(3):
    Ti = dt.train.tracks_from_video(DATA / 'sky_clip.mp4', sky_truth, paste_drones=2, seed=seed)
    T += Ti
print('all:', len(T), 'tracks,', sum(t['drone'] for t in T), 'drone')"""),
('code', """M = dt.train.train_classifier(T, out='my_classifiers.pkl')"""),
('md', """## What the shipped and the new classifier say about each track

The running evidence for each track, as the alarm stack would add it up."""),
('code', """import pickle
shipped = pickle.load(open(Path(dt.__file__).parent / 'models' / 'track_classifiers.pkl', 'rb'))
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8), sharey=True)
for a, (name, model) in zip(ax, (('shipped', shipped), ('retrained', M))):
    for tr in T:
        P, S = dt.train.classifier_scores(model, tr)
        a.plot(np.arange(len(S)) * 0.5, S, c='r' if tr['drone'] else 'gray', alpha=0.7)
    a.axhline(np.log(99), ls='--', c='k'); a.set_title(f'{name} classifier (red: drone tracks)'); a.set_xlabel('seconds into the track')
ax[0].set_ylabel('evidence S'); plt.show()"""),
('md', """Note: the retrained model has seen these tracks, so its curves look better than they would on new data. Always
judge on footage that was not used for training.

To use it: `dt.AlarmManager(tracker, models=None, **dt.train.load_classifiers('my_classifiers.pkl'))`.

Next: [06 the end-to-end pipeline](06_end_to_end_pipeline.ipynb)."""),
])

# ---------------------------------------------------------------------------------------------------- 06
nb('06_end_to_end_pipeline', 'End-to-end pipeline', [
('md', """# End to end: four cameras, one real flight, every step visible

This notebook runs the complete system on 15 s of the ETH dataset (`examples/eth_clip`: four ordinary cameras,
RTK GPS ground truth, never used for training) and shows what happens at every stage, with statistics:

1. **Setup**: where the cameras stand and what they see.
2. **Run**: the same loop a live site runs, written out step by step (detector → tracker → alarms), with timing.
3. **What it saw**: annotated camera views, the track on a map, height over time, 3D.
4. **How good was it**: position error, per-camera detection, identity, false detections.
5. **When did it alarm**: alarm level and evidence over time.
6. **What did it cost**: time per step and a projection to a Raspberry Pi.
7. **Export**: an annotated video of all four cameras.

Everything here is also what `dt.Pipeline` does in two lines; the long form just makes every step visible."""),
('code', SETUP + '\n' + ETH_LOAD + """
import time, collections
COL = [(0, 200, 255), (0, 255, 0), (255, 120, 0), (255, 0, 255), (0, 128, 255), (255, 255, 0), (160, 80, 255)]
QUIET = {'ground_object', 'thrown_object', 'background_clutter'}"""),
('md', """## 1. Setup: cameras and ground truth"""),
('code', """d, cams, frames, truth = load_eth()
fig = plt.figure(figsize=(13, 4.5)); ax = fig.add_subplot(1, 2, 1)
ax.plot(truth[:, 1], truth[:, 2], 'k-', lw=1, label='drone path (GPS)')
for c in cams:
    fwd = c.R[2]                                           # viewing direction in world coordinates
    ax.plot(*c.C[:2], 'g^', ms=9); ax.arrow(c.C[0], c.C[1], 12 * fwd[0], 12 * fwd[1], head_width=2, color='g')
    ax.text(c.C[0] + 2, c.C[1] + 2, f'cam{c.id}')
ax.set_aspect('equal'); ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)'); ax.legend(); ax.set_title('seen from above')
ax2 = fig.add_subplot(1, 2, 2); ax2.plot(truth[:, 0], truth[:, 3] - d['ground_z'], 'k-'); ax2.set_xlabel('time (s)')
ax2.set_ylabel('height above ground (m)'); ax2.set_title('drone height (GPS)'); plt.tight_layout(); plt.show()
dist = {c.id: np.linalg.norm(truth[:, 1:] - c.C, axis=1) for c in cams}
for c in cams: print(f'cam{c.id}: {c.w}x{c.h}, drone at {dist[c.id].min():.0f}-{dist[c.id].max():.0f} m, '
                     f'drone visible in {sum(1 for r in frames[c.id] if r["drone_x_px"])} of {len(frames[c.id])} frames')
print('geometry check:', dt.geometry_report(cams, truth[::30, 1:]))"""),
('md', """## 2. Run: detector → tracker → alarms

The loop below is `Pipeline.process` written out. Per camera frame:
* **detector**: candidates (motion × contrast) and CNN scores, at 480 px;
* **undistort** the detections and hand them to the **tracker**, together with blob size and contrast;
* twice per second: the **alarm stack** (classifier, evidence, physics rules).

Every stage is timed and its output counted."""),
('code', """pipe = dt.Pipeline(cams, ground_z=d['ground_z'])
T = collections.defaultdict(list)            # timings in ms
stats = collections.defaultdict(list)        # per camera: (t, candidates, detections, drone found?, other detections)
levels, evidence, track_pos = [], collections.defaultdict(list), collections.defaultdict(list)
next_alarm = 0.0
for i, t, k, im in eth_stream(cams, frames):
    cam = pipe.cams[i]; det = pipe.detectors[i]
    grey = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    if i not in pipe.alarm.skyline: pipe.alarm.set_skyline(i, grey)
    t0 = time.perf_counter()
    pts, scores, _ = det(grey, dt.rois_for(pipe.tracker, cam))
    t1 = time.perf_counter()
    und = cam.undistort(pts) if len(pts) else pts
    pipe.tracker.update(i, t, und, scores, det.last_attrs if len(pts) else None)
    t2 = time.perf_counter()
    T['detector'].append(1000 * (t1 - t0)); T['tracker'].append(1000 * (t2 - t1))
    r = frames[i][k]; hit = False; other = len(pts)
    if r['drone_x_px'] and len(pts):
        dd = np.hypot(pts[:, 0] - float(r['drone_x_px']), pts[:, 1] - float(r['drone_y_px'])); hit = bool((dd < 12).any()); other -= int((dd < 12).sum())
    stats[i].append((t, (getattr(det, 'last', None) or {}).get('n_candidates', 0), len(pts), hit if r['drone_x_px'] else None, other))
    if t >= next_alarm:                       # alarm stack twice per second
        t3 = time.perf_counter(); objs = pipe.objects(t); T['alarms'].append(1000 * (time.perf_counter() - t3))
        for o in objs:
            levels.append((t, o['id'], o['level'], o['range_observable']))
            evidence[o['id']].append((t, pipe.alarm.state.get(o['id'], {}).get('S', 0.0)))
            if o['range_observable']: track_pos[o['id']].append((t, *o['pos']))
        next_alarm = t + 0.5
print(f"{sum(len(v) for v in stats.values())} camera frames processed")"""),
('md', """## 3. What it saw"""),
('code', """# replay once more to grab annotated stills at three moments (cheap: tracker outputs are deterministic)
pipe2 = dt.Pipeline(cams, ground_z=d['ground_z']); stills = {}
moments = (4.0, 9.0, 14.0)
for i, t, k, im in eth_stream(cams, frames):
    pipe2.process(i, t, im)
    for m in moments:
        if abs(t - m) < 0.025 and (m, i) not in stills:
            tile = im.copy()
            for o in pipe2.objects(t):
                px = o['per_camera'][i]['pixel']
                if px is None or o['level'] in QUIET: continue
                x, y = int(px[0]), int(px[1]); c = COL[o['id'] % 7]
                cv2.rectangle(tile, (x - 14, y - 14), (x + 14, y + 14), c, 2)
                cv2.putText(tile, f"ID{o['id']} {o['level'] or ''}", (x - 14, y - 18), 0, 0.55, c, 2, cv2.LINE_AA)
            r = frames[i][k]
            if r['drone_x_px']: cv2.circle(tile, (int(float(r['drone_x_px'])), int(float(r['drone_y_px']))), 24, (255, 255, 255), 1)
            stills[(m, i)] = tile
fig, ax = plt.subplots(len(moments), 4, figsize=(16, 3.2 * len(moments)))
for a_row, m in zip(ax, moments):
    for a, c in zip(a_row, cams):
        if (m, c.id) in stills: a.imshow(cv2.cvtColor(stills[(m, c.id)], cv2.COLOR_BGR2RGB))
        a.set_title(f'cam{c.id}, t = {m:.0f} s', fontsize=10); a.axis('off')
plt.suptitle('boxes: tracks with ID and level; white circle: GPS truth'); plt.tight_layout(); plt.show()"""),
('code', """main = max(track_pos, key=lambda k: len(track_pos[k])); tr = np.array(track_pos[main])
fig = plt.figure(figsize=(15, 4.5))
ax = fig.add_subplot(1, 3, 1)
ax.plot(truth[:, 1], truth[:, 2], 'k-', lw=1, label='GPS'); ax.plot(tr[:, 1], tr[:, 2], 'r.', ms=4, label=f'track {main}')
for c in cams: ax.plot(*c.C[:2], 'g^')
ax.set_aspect('equal'); ax.legend(); ax.set_title('map')
ax = fig.add_subplot(1, 3, 2)
ax.plot(truth[:, 0], truth[:, 3] - d['ground_z'], 'k-', label='GPS'); ax.plot(tr[:, 0], tr[:, 3] - d['ground_z'], 'r.', ms=4, label='track')
ax.set_xlabel('time (s)'); ax.set_ylabel('height (m)'); ax.legend(); ax.set_title('height')
ax = fig.add_subplot(1, 3, 3, projection='3d')
ax.plot(truth[:, 1], truth[:, 2], truth[:, 3] - d['ground_z'], 'k-', lw=1); ax.plot(tr[:, 1], tr[:, 2], tr[:, 3] - d['ground_z'], 'r.', ms=3)
for c in cams: ax.scatter(*c.C[:2], c.C[2] - d['ground_z'], c='g', marker='^')
ax.set_title('3D'); plt.tight_layout(); plt.show()"""),
('md', """## 4. How good was it"""),
('code', """gt_at = lambda t: truth[np.argmin(abs(truth[:, 0] - t)), 1:]
err = np.array([np.linalg.norm(np.array(p[1:]) - gt_at(p[0])) for p in track_pos[main]])
rng = np.array([min(np.linalg.norm(gt_at(p[0]) - c.C) for c in cams) for p in track_pos[main]])
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
ax[0].plot(tr[:, 0], err); ax[0].set_xlabel('time (s)'); ax[0].set_ylabel('error (m)'); ax[0].set_title('position error over time')
ax[1].scatter(rng, err, s=8); ax[1].set_xlabel('distance to nearest camera (m)'); ax[1].set_ylabel('error (m)'); ax[1].set_title('error against distance')
ax[2].hist(err, bins=30); ax[2].set_xlabel('error (m)'); ax[2].set_title('error distribution'); plt.tight_layout(); plt.show()
covered = sum(1 for _, _, _, obs in levels if obs) and np.mean([any(o == main for _, o, _, _ in [l for l in levels if l[0] == t]) for t in sorted({l[0] for l in levels}) if t > 2])
print(f'position error: median {np.median(err):.2f} m, 90% below {np.percentile(err, 90):.2f} m, '
      f'{100 * np.mean(err < 1):.0f}% within 1 m, {100 * np.mean(err < 2):.0f}% within 2 m')
print(f'the drone kept one ID (ID {main}) in {100 * covered:.0f}% of the half-second checks after the first 2 s')
print(f'IDs ever created: {len({l[1] for l in levels})} (the drone plus short-lived clutter tracks)')"""),
('code', """rows = []
for c in cams:
    s = np.array([(a, b, cc, (-1 if h is None else int(h)), o) for a, b, cc, h, o in stats[c.id]], float)
    vis = s[:, 3] >= 0
    rows.append((c.id, s[:, 1].mean(), s[:, 2].mean(), 100 * s[vis, 3].mean() if vis.any() else float('nan'), s[:, 4].mean()))
print('camera | candidates/frame | detections/frame | drone detected (frames where visible) | other detections/frame')
for r in rows: print(f'cam{r[0]}   | {r[1]:16.1f} | {r[2]:16.2f} | {r[3]:37.0f}% | {r[4]:.2f}')
print('(other detections are mostly filtered later by the tracker and the classifier: only one confirmed track is the drone)')"""),
('md', """## 5. When did it alarm"""),
('code', """order = {None: 0, 'unconfirmed_object': 0, 'flying_object': 1, 'WATCH': 2, 'possible_drone': 3, 'DRONE': 4}
fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
for tid in sorted({l[1] for l in levels}):
    L = [(t, order.get(lv, 0)) for t, o, lv, _ in levels if o == tid]
    if len(L) < 4: continue
    L = np.array(L); ax[0].step(L[:, 0], L[:, 1], where='post', label=f'ID {tid}')
    E = np.array(evidence[tid]); ax[1].plot(E[:, 0], E[:, 1], label=f'ID {tid}')
ax[0].set_yticks(range(5)); ax[0].set_yticklabels(['not judged', 'flying', 'WATCH', 'possible', 'DRONE']); ax[0].legend(); ax[0].set_title('alarm level per track')
ax[1].axhline(np.log(9), ls='--', c='orange'); ax[1].axhline(np.log(99), ls='--', c='red'); ax[1].set_ylabel('evidence S'); ax[1].set_xlabel('time (s)')
plt.tight_layout(); plt.show()
first = {lv: min([t for t, o, l, _ in levels if o == main and order.get(l, 0) >= order[lv]], default=None) for lv in ('WATCH', 'possible_drone', 'DRONE')}
print('drone reached:', {k: (f'{v:.1f} s' if v is not None else 'not in this clip') for k, v in first.items()})
print('other tracks that reached WATCH or higher:', sorted({o for t, o, l, _ in levels if o != main and order.get(l, 0) >= 2}) or 'none')"""),
('md', """## 6. What did it cost"""),
('code', """n = sum(len(v) for v in stats.values())
det_ms, trk_ms, al_ms = np.mean(T['detector']), np.mean(T['tracker']), np.mean(T['alarms'])
print(f'detector: mean {det_ms:.1f} ms per camera frame (input 960 px, works at 480 px)')
print(f'tracker : mean {trk_ms:.2f} ms per camera frame (all cameras share one tracker)')
print(f'alarms  : mean {al_ms:.1f} ms per call, twice per second')
fps, ncam = 15, 4
load = ncam * fps * (det_ms + trk_ms) / 1000 + 2 * al_ms / 1000
print()
print(f'load for {ncam} cameras at {fps} fps on this computer: {load:.2f} CPU cores')
for f in (3, 4):
    print(f'if a Raspberry Pi 4 core is {f}x slower: {load * f:.1f} of its 4 cores')
print('(decoding the camera streams comes on top; use each camera’s small sub-stream)')"""),
('md', """## 7. Export an annotated video of all four cameras"""),
('code', """out = cv2.VideoWriter('end_to_end_eth.mp4', cv2.VideoWriter_fourcc(*'mp4v'), 15, (960, 540))
pipe3 = dt.Pipeline(cams, ground_z=d['ground_z']); last = {}; next_w = 0.0
for i, t, k, im in eth_stream(cams, frames):
    pipe3.process(i, t, im); last[i] = im
    if t < next_w or len(last) < 4: continue
    next_w = t + 1 / 15; objs = pipe3.objects(t); tiles = []
    for c in cams:
        tile = last[c.id].copy()
        for o in objs:
            px = o['per_camera'][c.id]['pixel']
            if px is None or o['level'] in QUIET: continue
            x, y = int(px[0]), int(px[1]); col = COL[o['id'] % 7]
            cv2.rectangle(tile, (x - 14, y - 14), (x + 14, y + 14), col, 2)
            cv2.putText(tile, f"ID{o['id']} {o['level'] or ''} {o['altitude_m']:.0f}m", (x - 14, y - 18), 0, 0.6, col, 2, cv2.LINE_AA)
        cv2.putText(tile, f'cam{c.id}  t={t:4.1f}s', (10, 30), 0, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(cv2.resize(tile, (480, 270)))
    out.write(np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]))
out.release(); print('wrote end_to_end_eth.mp4')"""),
('md', """That video is the same loop a live site would run, fed from files. To run on your own cameras, replace
`eth_stream` with frames from your camera streams and `cameras.json` with your calibration
(see [Using it](../docs/using-it.md)). The full evaluation on the whole flight is in [Results](../docs/results.md)."""),
])


# ---------------------------------------------------------------------------------------------------- 07
nb('07_zones_projections_operator', 'Zones, 2D / 3D views and the operator in the loop', [
('md', """# Zones, 2D / 3D views and the operator in the loop

The core reports *what* a track is and *why*. On top of that, `dronetrack.behaviour` reports *what it does* with
respect to zones on the site map: entering, leaving, loitering, approaching (with closing speed and time to the edge),
lost and picked up again. `dronetrack.viz` draws all of it in 2D, 3D and into the camera images, and
`Pipeline.feedback` lets an operator confirm or dismiss a track.

Risk scores and recommendations are site policy and live outside the core; `examples/risk_contract.py` is an example.

1. the challenge scenario (3 minutes near a fuel depot, then towards a restricted zone), simulated track states;
2. the real 4-camera flight with zones placed into that site;
3. operator feedback on the real flight;
4. an incident file."""),
('code', SETUP + """
import sys; sys.path.insert(0, '../examples')
from dronetrack import viz
from dronetrack.behaviour import BehaviourMonitor, BehaviourConfig, WorldZone
from dronetrack.record import incident_report
import zones_demo, risk_contract"""),
('md', """## 1. The challenge scenario

Track states come from a simple model, not from video, so this part tests the behaviour layer and the drawings,
not detection. The dashed ring around a zone is where dwell time is counted; the dotted rings show how far a drone
gets in 10 s and 30 s at 8 m/s, i.e. how much warning a track at that distance leaves."""),
('code', """rec, ext = zones_demo.run_loiter()
for e in rec.events_until(1e9):
    print(f"{e['t']:6.1f} s  {e['type']:<12} {e['reason']}")
for t in (100, 200):
    fig = viz.dashboard(rec, t, extent=ext, eta_rings_s=(10, 30), ring_speed_mps=8, tail_s=240, fov_range_m=250)
    display(fig)"""),
('md', """`approaching` needs three things: a closing speed above the track's own position noise, arrival within 30 s at
that speed, and a heading mostly at the zone. While circling, the drone is sometimes a little closer to the depot, but
it is reported as loitering, not as approaching every time it turns.

The same scenario through the operator-side example policy:"""),
('code', """zones = {z.name: z for z in rec.world_zones}
mon = BehaviourMonitor(rec.world_zones)
for t, objs, _ in rec.frames:
    mon.update(t, objs)
    if t in (60.0, 179.5, 210.0):
        o = objs[0]; sc = risk_contract.score(o, mon.status()[o['id']], zones)
        print(f"t={t:5.1f} s  score {sc['total']:3d}  " + ', '.join(f'{n} +{p}' for n, p, _ in sc['terms']))
        for a, why in risk_contract.recommend(sc, o): print('      ->', a)"""),
('md', """## 2. The real flight with zones

The bundled clip (4 cameras, 15 s). The site is only about 50 m across, so the zones are small and times are scaled
down (loiter after 5 s instead of minutes). Zones are drawn into every camera image with the lens distortion applied,
so the lines match the raw frames."""),
('code', """rec2, ext2 = zones_demo.run_eth()
for e in rec2.events_until(1e9):
    print(f"{e['t']:5.1f} s  #{e['track_id']}  {e['type']:<12} {e['reason']}")
fig = viz.new_figure(14, 8.5)
viz.dashboard(rec2, 13.0, extent=ext2, eta_rings_s=(3, 6), ring_speed_mps=3, tail_s=15, fov_range_m=40,
              images_at=rec2.images_at, fig=fig)
display(fig)"""),
('md', """## 3. Operator in the loop

The operator can say `drone`, `not_drone` or `clear` (undo) for any track:

* **drone**: the track is shown as DRONE from then on, with "operator confirmed" in the reason;
* **not_drone**: the track goes quiet (`dismissed`). It comes back only after 10 s *and* once *new* evidence collected
  after the decision reaches 99:1 (counted from zero, the same bar as the first alarm), so a dismissal cannot hide a
  drone that keeps flying like one, and a persistent false alarm does not bounce straight back.

Every decision is logged with the track's features: an audit trail, and labelled data for retraining on this site."""),
('code', """d = json.load(open(ETH / 'cameras.json'))
cams = [dt.Camera(c['id'], np.array(c['K']), np.array(c['R']), np.array(c['C']), c['width'], c['height'], dist=c['dist'])
        for c in d['cameras']]
pipe = dt.Pipeline(cams, ground_z=d['ground_z'])
caps = {c.id: cv2.VideoCapture(str(ETH / f'cam{c.id}.mp4')) for c in cams}
times = {c.id: [float(r['t_s']) for r in csv.DictReader(open(ETH / f'cam{c.id}_frames.csv'))] for c in cams}
timeline, nxt, drone = [], 0.0, None
for t, i in sorted((t, i) for i, ts in times.items() for t in ts):
    ok, im = caps[i].read(); pipe.process(i, t, im)
    if t < nxt: continue
    nxt = t + 0.5
    objs = {o['id']: o for o in pipe.objects(t)}
    if drone is None:
        drone = next((k for k, o in objs.items() if o['level'] in ('DRONE', 'possible_drone')), None)
    if drone is not None and abs(t - 12.5) < 0.26: pipe.feedback(drone, 'not_drone', t, note='looks like a bird to me')
    if drone in objs: timeline.append((t, objs[drone]['level'], objs[drone]['why'][:110]))
for t, lvl, why in timeline[-8:]:
    print(f'{t:5.1f} s  {lvl:<15} {why}')
print(); print('feedback log:', [(e['t'], e['label'], e['note'], e['level']) for e in pipe.feedback_log])"""),
('md', """Here the drone keeps flying like a drone after the dismissal, so the new evidence climbs; once it reaches
99:1 and 10 s have passed, the alarm comes back. The operator's "not a drone" lowers the alarm, it does not blind it.
(The clip ends 2.5 s after the decision, so the re-alarm itself is not reached here.)"""),
('md', """## 4. Incident file

`incident_report` collects the facts about one object (level changes with reasons, zone events, the 3D path),
following re-acquired tracks. It deliberately contains no risk judgement."""),
('code', """rep = incident_report(rec2, 5)
print(json.dumps({k: v for k, v in rep.items() if k not in ('path',)}, indent=1)[:1800])
print('...', len(rep['path']), 'path points')"""),
])


def build(key):
    title, cells = NB[key]
    n = nbf.v4.new_notebook()
    n['cells'] = [nbf.v4.new_markdown_cell(s) if kind == 'md' else nbf.v4.new_code_cell(s) for kind, s in cells]
    n.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
    p = ROOT / 'notebooks' / f'{key}.ipynb'
    NotebookClient(n, timeout=1800, kernel_name='python3', resources={'metadata': {'path': str(p.parent)}}).execute()
    nbf.write(n, p); print('wrote', p, flush=True)


if __name__ == '__main__':
    want = sys.argv[1:] or list(NB)
    for k in NB:
        if any(k.startswith(w) for w in want): build(k)
