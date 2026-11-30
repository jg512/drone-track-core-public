"""Fine-tune the candidate CNN on the EDTH 2026 Challenge 1 clips, leave one clip out (recipe fixed before any run).

    python scripts/train_c1/train_cnn_loco.py /path/to/challenge-1-cuas-tracking --out runs/c1_cnn

For each held-out clip h in seq1-4 a model is trained on the other three labelled clips and never sees h; an
all-four model is trained last (for the unlabelled seqs 5-8 and the ETH regression check only).

Training crops (all are the detector's own 5x24x24 input at its own working scale and lag):
  clip crops    every candidate the detector proposes on a fold clip. Label 1 if it lies inside the GT box (grown by
                half its longer edge, at least 10 px), 0 if it is more than two box diagonals away, else not used.
                All three aircraft classes count as 1 ("flying object vs clutter"; drone or not stays with the track
                classifier). Positives where the target is under 3 px at the working scale are dropped. seq3 is
                mined at 960 px (its target is ~2 px at 480 px), the others at 480 px; seq4 at both.
  COCO pasted   (variants B, C) organiser train-split objects (clips 1-14; clip 3 dropped when seq4 is held out),
                cut out with a feathered mask, rescaled to 3-24 px, pasted moving along smooth paths into frames of
                the fold clips and of the bundled ETH clip; their crops are positives.
  replay        candidates from the bundled ETH clip (all four cameras): label 1 at the ETH truth position, else the
                shipped CNN's own score as a soft label. The shipped training data is not in this repo; replay keeps
                the shipped behaviour where no organiser label says otherwise. At least half of every batch.
Variants: A = clip crops + replay; B (primary, declared in advance) = A + COCO pasted; C = B with hard negatives
(clip negatives the shipped CNN scores >= 0.5) weighted 2x. Same seed for all; B is also run with a second seed.
Start from the shipped weights, lr 3e-4, 6 epochs, no early stopping, same architecture (exported ONNX ~140 KB).
"""
import argparse, csv, json, sys
from pathlib import Path
import cv2, numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dronetrack.camdet import CameraDetector
from dronetrack import train as T

SEQS = (1, 2, 3, 4)
MINE_WIDTHS = {1: (480,), 2: (480,), 3: (960,), 4: (480, 960)}


def load_gt(path):
    gt = {}
    for line in Path(path).read_text().splitlines():
        p = line.split(','); gt.setdefault(int(p[0]), []).append(tuple(map(float, p[2:6])))
    return gt


def frames(video):
    cap = cv2.VideoCapture(str(video))
    while True:
        ok, im = cap.read()
        if not ok:
            return
        yield cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)


def mine_clip(video, gt, width):
    """Candidate crops with labels 1 / 0 (and -1 = not used), and the shipped CNN's score."""
    X, y, ps = [], [], []
    det = None
    for f, g in enumerate(frames(video), 1):
        if det is None:
            det = CameraDetector(width / g.shape[1], cued=False); det.keep_crops = True; det.threshold = 2.0; det.set_fps(30)
        det.last_all = None; det(g); A = det.last_all
        if A is None:
            continue
        boxes = gt.get(f, [])
        for crop, (u, v), p in zip(A['crops'], A['pts'], A['p']):
            lab = 0
            for (x, yy, w, h) in boxes:
                m = max(0.5 * max(w, h), 10.0); diag = np.hypot(w, h)
                if x - m <= u <= x + w + m and yy - m <= v <= yy + h + m:
                    lab = 1 if max(w, h) * det.s >= 3.0 else -1
                    break
                if np.hypot(u - (x + w / 2), v - (yy + h / 2)) <= 2 * max(diag, 10.0):
                    lab = -1
            X.append(crop); y.append(lab); ps.append(float(p))
    return np.array(X, np.uint8).reshape(-1, 5, 24, 24), np.array(y), np.array(ps)


def coco_sprites(root, drop_clips=()):
    d = json.load(open(root / 'dataset' / 'train' / '_annotations.coco.json')); ims = {i['id']: i for i in d['images']}
    out = []
    for a in d['annotations']:
        im = ims[a['image_id']]
        if im['video_id'] in drop_clips:
            continue
        x, y, w, h = a['bbox']
        if min(w, h) < 4:
            continue
        g = cv2.imread(str(root / 'dataset' / 'train' / im['file_name']), cv2.IMREAD_GRAYSCALE)
        pad = int(0.15 * max(w, h)) + 1
        x0, y0 = max(int(x) - pad, 0), max(int(y) - pad, 0)
        patch = g[y0:int(y + h) + pad, x0:int(x + w) + pad].astype(np.float32)
        if patch.size == 0:
            continue
        ph, pw = patch.shape
        # feathered mask: object box at full weight, soft edge, no rectangular background rim
        m = np.zeros_like(patch); m[pad:ph - pad, pad:pw - pad] = 1.0
        m = cv2.GaussianBlur(m, (0, 0), max(1.0, 0.12 * max(w, h)))
        bg = np.median(np.r_[patch[0], patch[-1], patch[:, 0], patch[:, -1]])
        out.append((patch - bg, m))
    return out


def mine_pasted(video, sprites, width, n=2, seed=0, max_frames=150):
    """Paste COCO cut-outs (3-24 px at the working scale) moving along smooth paths; crops at their positions."""
    r = np.random.default_rng(seed); X = []
    det = None; items = []
    for f, g in enumerate(frames(video)):
        if f >= max_frames:
            break
        if det is None:
            det = CameraDetector(width / g.shape[1], cued=False); det.keep_crops = True; det.threshold = 2.0; det.set_fps(30)
            H, W = g.shape
            for _ in range(n):
                k = int(r.integers(len(sprites))); size = r.uniform(3, 24) / det.s
                items.append(dict(k=k, size=size, p=np.array([r.uniform(.15, .85) * W, r.uniform(.1, .6) * H]),
                                  v=r.normal(0, 3, 2) / det.s * 0.5, a=r.normal(0, .05, 2) / det.s))
        g = g.astype(np.float32); pos = []
        for it in items:
            it['v'] = it['v'] + it['a'] * r.normal(1, .5); it['p'] = it['p'] + it['v']
            it['p'] = np.clip(it['p'], [20, 20], [g.shape[1] - 20, g.shape[0] - 20])
            patch, m = sprites[it['k']]; sc = it['size'] / max(patch.shape)
            pr = cv2.resize(patch, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA); mr = cv2.resize(m, (pr.shape[1], pr.shape[0]), interpolation=cv2.INTER_AREA)
            x0, y0 = int(it['p'][0] - pr.shape[1] / 2), int(it['p'][1] - pr.shape[0] / 2)
            if x0 < 0 or y0 < 0 or x0 + pr.shape[1] > g.shape[1] or y0 + pr.shape[0] > g.shape[0] or pr.size == 0:
                continue
            reg = g[y0:y0 + pr.shape[0], x0:x0 + pr.shape[1]]
            g[y0:y0 + pr.shape[0], x0:x0 + pr.shape[1]] = reg + mr * pr
            pos.append(it['p'].copy())
        g = g.clip(0, 255).astype(np.uint8)
        det.last_all = None; det(g); A = det.last_all
        if A is None or not pos or f < 5:
            continue
        P = np.array(pos)
        for crop, (u, v) in zip(A['crops'], A['pts']):
            if np.min(np.hypot(P[:, 0] - u, P[:, 1] - v)) < 8.0 / det.s:
                X.append(crop)
    return np.array(X, np.uint8).reshape(-1, 5, 24, 24)


def mine_replay():
    eth = ROOT / 'examples' / 'eth_clip'; cams = json.load(open(eth / 'cameras.json'))['cameras']
    X, y = [], []
    for c in cams:
        rows = list(csv.DictReader(open(eth / f"cam{c['id']}_frames.csv")))
        det = CameraDetector(480 / c['width'], cued=False); det.keep_crops = True; det.threshold = 2.0
        for r, g in zip(rows, frames(eth / f"cam{c['id']}.mp4")):
            det.last_all = None; det(g); A = det.last_all
            if A is None:
                continue
            tx = (float(r['drone_x_px']), float(r['drone_y_px'])) if r['drone_x_px'] else None
            for crop, (u, v), p in zip(A['crops'], A['pts'], A['p']):
                X.append(crop); y.append(1.0 if tx is not None and np.hypot(u - tx[0], v - tx[1]) < 8 else float(p))
    return np.array(X, np.uint8).reshape(-1, 5, 24, 24), np.array(y, np.float32)


def fit(Xc, yc, wc, Xr, yr, out, seed=0, epochs=6, lr=3e-4):
    """Fine-tune from the shipped weights; every batch is half replay, half new crops."""
    import torch, torch.nn as nn
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = T.load_shipped_cnn(); opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-4)
    Xc_t, yc_t, wc_t = torch.from_numpy(Xc), torch.from_numpy(yc.astype(np.float32)), torch.from_numpy(wc.astype(np.float32))
    Xr_t, yr_t = torch.from_numpy(Xr), torch.from_numpy(yr)
    pos = float((yc == 1).sum()); neg = float((yc == 0).sum()); pw = max(1.0, neg / max(pos, 1.0)) ** 0.5
    steps = max(1, len(Xc) // 128) * epochs
    for it in range(steps):
        jc = torch.from_numpy(rng.integers(len(Xc), size=128)); jr = torch.from_numpy(rng.integers(len(Xr), size=128))
        xb = torch.cat([Xc_t[jc], Xr_t[jr]]).float() / 255; yb = torch.cat([yc_t[jc], yr_t[jr]])
        wb = torch.cat([wc_t[jc] * torch.where(yc_t[jc] > 0.5, pw, 1.0), torch.ones(128)])
        if rng.random() < .5: xb = xb.flip(3)
        xb = torch.rot90(xb, int(rng.integers(4)), (2, 3))
        loss = (nn.functional.binary_cross_entropy_with_logits(net(xb), yb, reduction='none') * wb).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    torch.onnx.export(net, torch.zeros(1, 5, 24, 24), str(out), input_names=['x'], output_names=['y'],
                      dynamic_axes={'x': {0: 'n'}, 'y': {0: 'n'}}, opset_version=17, dynamo=False)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('root'); ap.add_argument('--out', default='runs/c1_cnn')
    a = ap.parse_args(); root, out = Path(a.root), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    te = root / 'tracking_eval'
    cache = out / 'crops.npz'
    if cache.exists():
        Z = dict(np.load(cache, allow_pickle=True)); clip = Z['clip'].item(); Xr, yr = Z['Xr'], Z['yr']
    else:
        clip = {}
        for s in SEQS:
            gt = load_gt(te / f'seq_{s:04d}' / 'gt' / 'gt.txt'); parts = [mine_clip(te / f'seq_{s:04d}' / 'video.mp4', gt, w) for w in MINE_WIDTHS[s]]
            clip[s] = tuple(np.concatenate([p[i] for p in parts]) for i in range(3))
            print(f'seq{s}: {len(clip[s][1])} crops, {int((clip[s][1] == 1).sum())} positive, {int((clip[s][1] == 0).sum())} negative', flush=True)
        Xr, yr = mine_replay(); print('replay crops', len(yr), 'ETH truth positives', int((yr == 1).sum()), flush=True)
        np.savez_compressed(cache, clip=np.array(clip, dtype=object), Xr=Xr, yr=yr)
    folds = [(h, [s for s in SEQS if s != h]) for h in SEQS] + [('all', list(SEQS))]
    for h, tr in folds:
        drop = (3,) if h == 4 else ()            # train clip 3 looks like seq4 (similarity 0.96)
        sprites = coco_sprites(root, drop_clips=drop)
        Xp = np.concatenate([mine_pasted(te / f'seq_{s:04d}' / 'video.mp4', sprites, 480, seed=s) for s in tr] +
                            [mine_pasted(ROOT / 'examples' / 'eth_clip' / 'cam2.mp4', sprites, 480, seed=11)])
        Xc = np.concatenate([clip[s][0] for s in tr]); yc = np.concatenate([clip[s][1] for s in tr]); pc = np.concatenate([clip[s][2] for s in tr])
        keep = yc >= 0; Xc, yc, pc = Xc[keep], yc[keep], pc[keep]
        for var, seed in (('A', 0), ('B', 0), ('C', 0), ('B', 1)):
            if var == 'A':
                X, y, w = Xc, yc, np.ones(len(yc))
            else:
                X = np.concatenate([Xc, Xp]); y = np.concatenate([yc, np.ones(len(Xp))]); w = np.ones(len(y))
                if var == 'C':
                    w[:len(yc)][(yc == 0) & (pc >= 0.5)] = 2.0
            path = out / f'cnn_fold{h}_{var}_s{seed}.onnx'
            fit(X, y, w, Xr, yr, path, seed=seed)
            print(f'fold {h} variant {var} seed {seed}: {len(y)} crops ({int((y == 1).sum())} positive, {len(Xp) if var != "A" else 0} pasted) -> {path.name}', flush=True)


if __name__ == '__main__':
    main()
