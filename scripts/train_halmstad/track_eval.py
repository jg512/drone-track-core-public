"""Tracking numbers on Halmstad clips (shown tracks = levels the console shows), for a CNN and tracker switches.

    python scripts/train_halmstad/track_eval.py --split lock --cnn shipped
    python scripts/train_halmstad/track_eval.py --split dev --cnn runs/halm/cnn_halm.onnx --birth gated

Per clip with a labelled box: frames with a shown track on the object (recall), frame of the first one, and false
shown track-frames (shown tracks not on the object) per frame. Bird clips: the bird counts as the object too (the
tracking question); a DRONE level on it is reported separately by control.py.
"""
import argparse, sys
from multiprocessing import Pool
from pathlib import Path
import cv2, numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1])); sys.path.insert(0, str(HERE))
import dronetrack as dt
from halmstad import clips, boxes

QUIET = {'ground_object', 'thrown_object', 'background_clutter'}


def _run(args):
    c, cnn, birth = args
    import dronetrack.tracker as T
    bx = boxes(c); cap = cv2.VideoCapture(c['video']); W, H = int(cap.get(3)), int(cap.get(4))
    p = dt.Pipeline.single_camera(W, H, cnn_path=None if cnn == 'shipped' else cnn)
    p.tracker.cfg.single_cam_fast_birth = birth != 'off'
    if birth == 'plain':
        p.tracker.cfg.confirm_llr_birth_gate = False
    f = 0; n_gt = hit = fp = 0; first = None
    while True:
        ok, im = cap.read()
        if not ok:
            break
        t = f / 30.0; p.process(0, t, im)
        b = bx[f] if f < len(bx) else None
        shown = [o for o in p.objects(t) if o['per_camera'][0]['pixel'] is not None and o['level'] not in QUIET]
        on = lambda px: b is not None and b[0] - max(.5 * max(b[2], b[3]), 10) <= px[0] <= b[0] + b[2] + max(.5 * max(b[2], b[3]), 10) \
            and b[1] - max(.5 * max(b[2], b[3]), 10) <= px[1] <= b[1] + b[3] + max(.5 * max(b[2], b[3]), 10)
        hits = [o for o in shown if on(o['per_camera'][0]['pixel'])]
        if b is not None:
            n_gt += 1
            if hits:
                hit += 1; first = first if first is not None else f + 1
        fp += len(shown) - (1 if hits else 0)
        f += 1
    return dict(clip=Path(c['video']).stem, cls=c['cls'], n_gt=n_gt, hit=hit, first=first, fp=fp, frames=f)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--split', default='lock'); ap.add_argument('--cnn', default='shipped')
    ap.add_argument('--birth', default='off', choices=['off', 'gated', 'plain']); ap.add_argument('--jobs', type=int, default=2)
    a = ap.parse_args()
    C = [c for c in clips() if c['split'] == a.split]
    if a.split == 'dev':
        C = C[::3]                      # every third development clip (runtime); fixed before any run
    with Pool(a.jobs) as pool:
        R = pool.map(_run, [(c, a.cnn, a.birth) for c in C], chunksize=2)
    print(f'split={a.split} cnn={a.cnn} birth={a.birth}')
    for cls in ('DRONE', 'AIRPLANE', 'HELICOPTER', 'BIRD', 'all'):
        rr = [r for r in R if cls == 'all' or r['cls'] == cls]
        fs = [r['first'] for r in rr if r['first'] is not None]
        print(f"  {cls:10s} recall {sum(r['hit'] for r in rr) / max(sum(r['n_gt'] for r in rr), 1):.3f}  "
              f"first shown median {np.median(fs) if fs else float('nan'):.0f} (clips with a track {len(fs)}/{len(rr)})  "
              f"false shown/frame {sum(r['fp'] for r in rr) / max(sum(r['frames'] for r in rr), 1):.3f}", flush=True)


if __name__ == '__main__':
    main()
