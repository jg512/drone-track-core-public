"""Retrain the two learned parts on your own footage.

    from dronetrack import train

    # 1. the CNN that looks at each candidate
    X, y = train.mine_crops('my_video.mp4', truth)          # truth: {frame: [(x, y), ...]} drone pixel positions
    Xs, ys = train.mine_crops('empty_sky.mp4', {}, paste_drones=3)   # synthetic drones pasted into drone-free video
    train.train_cnn(np.r_[X, Xs], np.r_[y, ys], out='my_cnn.onnx')      # starts from the shipped weights

    # 2. the track classifier
    T = train.tracks_from_video('my_video.mp4', truth)       # tracks with a drone / not-drone label
    train.train_classifier(T, out='my_classifiers.pkl')

Then: `CameraDetector(scale, onnx_path='my_cnn.onnx')` and
`AlarmManager(tracker, models=None, **train.load_classifiers('my_classifiers.pkl'))`.

The CNN part needs PyTorch (`pip install torch onnx`); everything else only needs what dronetrack already uses.
Label quality matters more than quantity: a few minutes of video from your own cameras, with drones and the clutter
your site really has, does more than hours of someone else's.
"""
from __future__ import annotations
import math
import pickle
from pathlib import Path
import numpy as np
import cv2

from .camdet import CameraDetector, MODELS
from .features import tracks_with_attrs, features_v3

W_WIN, STRIDE, CTX = 30, 15, 90


# ------------------------------------------------------------------ synthetic drones
class Paster:
    """Pastes small synthetic quadcopters (3-12 px, four arms, slightly blurred) into grey frames and moves them along
    smooth random paths. Use it on video *without* drones to get positives in your own clutter."""

    def __init__(self, W, H, n=3, seed=0, size=(3, 12), speed=(0.5, 5.0)):
        r = np.random.default_rng(seed); self.r, self.W, self.H = r, W, H; self.items = []; self.sprites = {}
        for _ in range(n):
            s, sp, a = r.uniform(*size), r.uniform(*speed), r.uniform(0, 2 * np.pi)
            self.items.append(dict(p=np.array([r.uniform(.15, .85) * W, r.uniform(.15, .85) * H]),
                                   v=sp * np.array([np.cos(a), np.sin(a)]), sp=sp, s=s,
                                   c=r.uniform(25, 60) * (1 if r.random() < 0.2 else -1)))

    def _sprite(self, s):
        k = int(np.ceil(s * 1.6)) | 1; m = np.zeros((k * 3, k * 3), np.float32); c = k * 1.5
        cv2.circle(m, (int(c * 2), int(c * 2)), max(1, int(round(s * 0.7))), 1.0, -1, cv2.LINE_AA, 1)
        for a in (45, 135, 225, 315):
            e = (int((c + np.cos(np.radians(a)) * s * 0.75) * 2), int((c + np.sin(np.radians(a)) * s * 0.75) * 2))
            cv2.line(m, (int(c * 2), int(c * 2)), e, 1.0, max(1, int(s * 0.24)), cv2.LINE_AA, 1)
            cv2.circle(m, e, max(1, int(s * 0.36)), 1.0, -1, cv2.LINE_AA, 1)
        return cv2.GaussianBlur(m, (0, 0), 0.7)

    def step(self, grey):
        g = grey.astype(np.float32); pos = []
        for it in self.items:
            it['v'] = 0.97 * it['v'] + self.r.normal(0, 0.25, 2); it['v'] *= it['sp'] / max(np.linalg.norm(it['v']), 1e-6)
            p = it['p'] + it['v']
            for d, lim in ((0, self.W), (1, self.H)):
                if p[d] < .08 * lim or p[d] > .92 * lim: it['v'][d] *= -1; p[d] = np.clip(p[d], .08 * lim, .92 * lim)
            it['p'] = p; sp = self.sprites.setdefault(round(it['s'], 1), self._sprite(it['s']))
            h = sp.shape[0]; x0, y0 = int(round(p[0])) - h // 2, int(round(p[1])) - h // 2
            xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + h, self.W), min(y0 + h, self.H)
            if xa < xb and ya < yb:
                g[ya:yb, xa:xb] = np.clip(g[ya:yb, xa:xb] + sp[ya - y0:yb - y0, xa - x0:xb - x0] * it['c'], 0, 255)
            pos.append(p.copy())
        return g.astype(np.uint8), np.array(pos)


def _frames(video, max_frames=None):
    cap = cv2.VideoCapture(str(video)); f = 0
    while max_frames is None or f < max_frames:
        ok, im = cap.read()
        if not ok: break
        yield f, cv2.cvtColor(im, cv2.COLOR_BGR2GRAY); f += 1


# ------------------------------------------------------------------ CNN
def mine_crops(video, truth: dict, radius: float = 8.0, every: int = 2, paste_drones: int = 0,
               process_width: float = 480.0, max_frames=None, seed=0):
    """Run the candidate stage over a video and cut the CNN's input crop around every candidate.
    truth: {frame_index: [(x, y), ...]} drone positions in video pixels (empty dict = video without drones).
    paste_drones: paste that many synthetic drones in (their positions are added to the truth).
    Returns X (N, 5, 24, 24) uint8 and y (N,) 0/1."""
    det = None; P = None; X, y = [], []
    for f, g in _frames(video, max_frames):
        if det is None:
            det = CameraDetector(process_width / g.shape[1], cued=False); det.keep_crops = True; det.threshold = 2.0
            if paste_drones: P = Paster(g.shape[1], g.shape[0], n=paste_drones, seed=seed)
        pos = []
        if P is not None:
            g, pp = P.step(g); pos = [tuple(p) for p in pp]
        det.last_all = None
        det(g)
        A = det.last_all
        if A is None or f % every: continue
        gt = np.array(list(truth.get(f, [])) + pos, float).reshape(-1, 2)
        for crop, (x, yy) in zip(A['crops'], A['pts']):
            lab = int(len(gt) > 0 and np.min(np.hypot(gt[:, 0] - x, gt[:, 1] - yy)) < radius)
            X.append(crop); y.append(lab)
    return np.array(X, np.uint8).reshape(-1, 5, 24, 24), np.array(y, np.int64)


def _tinynet():
    import torch.nn as nn

    class TinyNet(nn.Module):
        """The shipped CNN's layout (batch-norm already folded into the convolutions, hence the Identity slots)."""
        def __init__(self, w=16):
            super().__init__()
            self.f = nn.Sequential(nn.Conv2d(5, w, 3, padding=1), nn.Identity(), nn.ReLU(),
                                   nn.Conv2d(w, w, 3, padding=1, stride=2), nn.Identity(), nn.ReLU(),
                                   nn.Conv2d(w, 2 * w, 3, padding=1), nn.Identity(), nn.ReLU(),
                                   nn.Conv2d(2 * w, 2 * w, 3, padding=1, stride=2), nn.Identity(), nn.ReLU(),
                                   nn.Conv2d(2 * w, 2 * w, 3, padding=1), nn.ReLU(),
                                   nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Linear(2 * w, 1))

        def forward(self, x):                      # per-crop brightness normalisation, as in the shipped model
            I = x[:, :3]; mu = I[:, :1].mean(dim=(2, 3), keepdim=True); sd = I[:, :1].std(dim=(2, 3), keepdim=True) + 0.02
            import torch
            return self.f(torch.cat([(I - mu) / sd, x[:, 3:] / sd], 1)).squeeze(1)
    return TinyNet()


def load_shipped_cnn(onnx_path=MODELS / 'cnn_detector.onnx'):
    """The shipped CNN as a PyTorch module, to fine-tune instead of starting from scratch."""
    import onnx, torch
    from onnx import numpy_helper
    net = _tinynet(); sd = net.state_dict()
    W = {i.name: numpy_helper.to_array(i) for i in onnx.load(str(onnx_path)).graph.initializer}
    net.load_state_dict({k: torch.from_numpy(W[k].copy()) for k in sd})
    return net


def train_cnn(X, y, out='my_cnn.onnx', epochs: int = 6, start: str = 'shipped', lr: float = 1e-3, seed: int = 0,
              val_frac: float = 0.15):
    """Train (default: fine-tune the shipped weights) and export to ONNX. Prints validation recall and
    false-positive rate at score 0.5 on a random hold-out of the crops. Returns the PyTorch model."""
    import torch, torch.nn as nn
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = load_shipped_cnn() if start == 'shipped' else _tinynet()
    idx = rng.permutation(len(X)); nv = int(len(X) * val_frac); va, tr = idx[:nv], idx[nv:]
    Xt = torch.from_numpy(X[tr]); yt = torch.from_numpy(y[tr]).float()
    pw = torch.tensor(max(1.0, float((yt == 0).sum()) / max(float(yt.sum()), 1.0)) ** 0.5)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-4); lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(Xt)); tot = 0.0
        for b in range(0, len(Xt), 256):
            j = perm[b:b + 256]; xb = Xt[j].float() / 255
            if np.random.rand() < .5: xb = xb.flip(3)
            xb = torch.rot90(xb, int(np.random.randint(4)), (2, 3))
            loss = lossf(net(xb), yt[j]); opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss.detach()) * len(j)
        net.eval()
        with torch.no_grad():
            pv = torch.sigmoid(net(torch.from_numpy(X[va]).float() / 255)).numpy() if nv else np.zeros(0)
        yv = y[va]
        rec = float((pv[yv == 1] >= .5).mean()) if (yv == 1).any() else float('nan')
        fpr = float((pv[yv == 0] >= .5).mean()) if (yv == 0).any() else float('nan')
        print(f'epoch {ep + 1}/{epochs}  loss {tot / len(Xt):.4f}  val recall {rec:.3f}  val false-positive rate {fpr:.3f}')
    torch.onnx.export(net, torch.zeros(1, 5, 24, 24), str(out), input_names=['x'], output_names=['y'],
                      dynamic_axes={'x': {0: 'n'}, 'y': {0: 'n'}}, opset_version=17, dynamo=False)
    print('saved', out)
    return net


# ------------------------------------------------------------------ track classifier
def tracks_from_video(video, truth: dict, onnx_path=None, process_width: float = 480.0, radius: float = 10.0,
                      paste_drones: int = 0, max_frames=None, seed=0):
    """Detect and link tracks in one video (single camera) and label each track: drone if at least half of its
    points are within `radius` px of a truth position. Returns a list of track dicts with key 'drone'."""
    det = None; P = None; dets = []; tpos = []
    for f, g in _frames(video, max_frames):
        if det is None:
            det = CameraDetector(process_width / g.shape[1], onnx_path, cued=False)
            if paste_drones: P = Paster(g.shape[1], g.shape[0], n=paste_drones, seed=seed)
        pos = []
        if P is not None:
            g, pp = P.step(g); pos = [tuple(p) for p in pp]
        pts, sc, _ = det(g)
        A = det.last_attrs if len(pts) else np.zeros((0, 4))
        dets.append(np.c_[pts, sc, A] if len(pts) else np.zeros((0, 7)))
        tpos.append(np.array(list(truth.get(f, [])) + pos, float).reshape(-1, 2))
    T = tracks_with_attrs(dets)
    for tr in T:
        on = [len(tpos[f]) > 0 and np.min(np.hypot(*(tpos[f] - xy).T)) < radius for f, xy in zip(tr['f'], tr['xy'])]
        tr['drone'] = bool(np.mean(on) >= 0.5)
    return T


def _window_set(T):
    Xw, yw, Xt, yt = [], [], [], []
    for tr in T:
        d = {k: list(tr[k]) for k in ('xy', 'p', 'c', 'a', 'f')}; n = len(d['f'])
        Xt.append(features_v3(d)); yt.append(int(tr['drone']))
        for s in range(0, n - W_WIN + 1, STRIDE):
            sub = {k: v[s:s + W_WIN] for k, v in d.items()}; c0 = max(0, s + W_WIN - CTX)
            Xw.append(features_v3(sub, {k: v[c0:s + W_WIN] for k, v in d.items()})); yw.append(int(tr['drone']))
    return np.array(Xw), np.array(yw), np.array(Xt), np.array(yt)


def train_classifier(tracks, out='my_classifiers.pkl', add_shipped_data: bool = False):
    """Train the two classifiers the alarm stack uses: one on 1 s windows (feeds the evidence counter) and one on
    whole tracks (the final check for DRONE). Gradient-boosted trees, same settings as the shipped models."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    mk = lambda: HistGradientBoostingClassifier(max_iter=300, max_depth=4, learning_rate=0.06, class_weight='balanced',
                                                l2_regularization=1.0, random_state=0)
    Xw, yw, Xt, yt = _window_set(tracks)
    if len(set(yw)) < 2 or len(set(yt)) < 2:
        raise ValueError('need both drone and non-drone tracks')
    M = dict(window=mk().fit(Xw, yw), whole=mk().fit(Xt, yt), features='v3', note='trained with dronetrack.train')
    pickle.dump(M, open(out, 'wb'))
    print(f'saved {out}: {len(tracks)} tracks ({int(yt.sum())} drone), {len(yw)} windows')
    return M


def load_classifiers(path):
    """Keyword arguments for AlarmManager: AlarmManager(tracker, models=None, **load_classifiers(path))."""
    M = pickle.load(open(path, 'rb'))
    return dict(clf=M['whole'], win_clf=M['window'], feature_fn=features_v3 if M.get('features') == 'v3' else None)


def classifier_scores(M, track):
    """Per-window drone probability and the running evidence (log-odds, SPRT) for one track: what the alarm
    stack sees. Useful for plots."""
    d = {k: list(track[k]) for k in ('xy', 'p', 'c', 'a', 'f')}; n = len(d['f']); P, S, s_ = [], [], 0.0
    for s in range(0, n - W_WIN + 1, STRIDE):
        sub = {k: v[s:s + W_WIN] for k, v in d.items()}; c0 = max(0, s + W_WIN - CTX)
        x = features_v3(sub, {k: v[c0:s + W_WIN] for k, v in d.items()}) if M.get('features') == 'v3' else None
        p = float(np.clip(M['window'].predict_proba(x[None])[0, 1], 1e-4, 1 - 1e-4))
        s_ = max(s_ + float(np.clip(math.log(p / (1 - p)), -4, 4)) * 0.5, -math.log(99)); P.append(p); S.append(s_)
    return np.array(P), np.array(S)
