"""Fine-tune the candidate CNN on Halmstad visible clips of the development sessions (recipe fixed before any run).

    python scripts/train_halmstad/train_cnn.py --out runs/halm/cnn_halm.onnx

Crops are the detector's own 5x24x24 input at 480 px working width and lag 2, at every candidate it proposes.
Drone, airplane and helicopter clips: a candidate inside the labelled box (grown by half its longer edge, at least
10 px) is a positive ("flying object"), more than two box diagonals away a negative, in between unused; positives
whose target is under 3 px at the working scale are dropped. Bird clips are ignored by the CNN (the track
classifier decides birds). Replay of the bundled ETH clip (label 1 at its truth, else the shipped CNN's own score) is
half of every batch. Shipped weights as the start, lr 3e-4, 6 epochs, seed 0, same architecture.
No organiser data is used.
"""
import argparse, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1])); sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'train_c1'))
from halmstad import clips, boxes
import train_cnn_loco as L


def _mine(c):
    gt = {f + 1: [b] for f, b in enumerate(boxes(c)) if b is not None}
    X, y, p = L.mine_clip(c['video'], gt, 480)
    return X, y, p


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default='runs/halm/cnn_halm.onnx'); ap.add_argument('--jobs', type=int, default=2)
    a = ap.parse_args(); out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    cache = out.with_suffix('.crops.npz')
    if cache.exists():
        Z = np.load(cache); X, y, p, Xr, yr = Z['X'], Z['y'], Z['p'], Z['Xr'], Z['yr']
    else:
        C = [c for c in clips() if c['split'] == 'dev' and c['cls'] != 'BIRD']
        with Pool(a.jobs) as pool:
            R = pool.map(_mine, C, chunksize=4)
        X = np.concatenate([r[0] for r in R]); y = np.concatenate([r[1] for r in R]); p = np.concatenate([r[2] for r in R])
        Xr, yr = L.mine_replay()
        np.savez_compressed(cache, X=X, y=y, p=p, Xr=Xr, yr=yr)
    keep = y >= 0; X, y = X[keep], y[keep]
    print(f'{len(y)} crops: {int((y == 1).sum())} positive, {int((y == 0).sum())} negative; replay {len(yr)}', flush=True)
    L.fit(X, y, np.ones(len(y)), Xr, yr, out, seed=0)
    print('saved', out)


if __name__ == '__main__':
    main()
