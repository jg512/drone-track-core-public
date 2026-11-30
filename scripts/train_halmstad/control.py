"""Halmstad control and evaluation.

    python scripts/train_halmstad/control.py tracks --cnn shipped --out runs/halm/tracks_shipped.pkl   # dev-session tracks
    python scripts/train_halmstad/control.py fit runs/halm/tracks_shipped.pkl runs/halm/clf_ctrl.pkl
    python scripts/train_halmstad/control.py eval --cnn shipped --clf shipped|runs/halm/clf_ctrl.pkl      # locked sessions

eval runs the full single-camera Pipeline on every locked clip and reports: drone clips reaching DRONE on the drone
(and when), non-drone tracks reaching DRONE (false DRONE), and per class.
"""
import argparse, pickle, sys
from multiprocessing import Pool
from pathlib import Path
import cv2, numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import dronetrack as dt
from dronetrack import train as T
from halmstad import clips, boxes

DRONE_LEVELS = {'DRONE', 'DRONE_single'}


def _truth(c):
    if c['cls'] != 'DRONE':
        return {}
    return {f: [(x + w / 2, y + h / 2)] for f, b in enumerate(boxes(c)) if b is not None for (x, y, w, h) in [b]}


def _tracks(args):
    c, cnn = args
    T_ = T.tracks_from_video(c['video'], _truth(c), onnx_path=None if cnn == 'shipped' else cnn)
    for tr in T_:
        tr['clip'] = Path(c['video']).stem; tr['cls'] = c['cls']
    return T_


def _eval(args):
    c, cnn, clf = args
    bx = boxes(c); cap = cv2.VideoCapture(c['video']); W, H = int(cap.get(3)), int(cap.get(4))
    p = dt.Pipeline.single_camera(W, H, cnn_path=None if cnn == 'shipped' else cnn, classifiers=None if clf == 'shipped' else clf)
    f = 0; first_on = None; false_ids = set(); ids = set(); on_ids = set()
    while True:
        ok, im = cap.read()
        if not ok:
            break
        t = f / 30.0; p.process(0, t, im)
        b = bx[f] if f < len(bx) else None
        for o in p.objects(t):
            px = o['per_camera'][0]['pixel']
            if px is None:
                continue
            ids.add(o['id'])
            on = b is not None and b[0] - 10 <= px[0] <= b[0] + b[2] + 10 and b[1] - 10 <= px[1] <= b[1] + b[3] + 10
            if c['cls'] == 'DRONE' and on:
                on_ids.add(o['id'])
                if o['level'] in DRONE_LEVELS and first_on is None:
                    first_on = t
            elif o['level'] in DRONE_LEVELS and (c['cls'] != 'DRONE' or o['id'] not in on_ids):
                false_ids.add(o['id'])
        f += 1
    return dict(clip=Path(c['video']).stem, cls=c['cls'], drone_alarm_s=first_on, false_drone_tracks=len(false_ids), tracks=len(ids))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('args', nargs='*')
    ap.add_argument('--cnn', default='shipped'); ap.add_argument('--clf', default='shipped'); ap.add_argument('--out')
    ap.add_argument('--split', default='lock'); ap.add_argument('--jobs', type=int, default=2)
    a = ap.parse_args()
    if a.cmd == 'tracks':
        C = [c for c in clips() if c['split'] == 'dev']
        with Pool(a.jobs) as pool:
            R = pool.map(_tracks, [(c, a.cnn) for c in C], chunksize=4)
        tr = [t for r in R for t in r]
        Path(a.out).parent.mkdir(parents=True, exist_ok=True); pickle.dump(tr, open(a.out, 'wb'))
        print(len(tr), 'tracks,', sum(t['drone'] for t in tr), 'drone')
    elif a.cmd == 'fit':
        T.train_classifier(pickle.load(open(a.args[0], 'rb')), out=a.args[1])
    elif a.cmd == 'eval':
        C = [c for c in clips() if c['split'] == a.split]
        with Pool(a.jobs) as pool:
            R = pool.map(_eval, [(c, a.cnn, a.clf) for c in C], chunksize=2)
        dr = [r for r in R if r['cls'] == 'DRONE']; nd = [r for r in R if r['cls'] != 'DRONE']
        hit = [r['drone_alarm_s'] for r in dr if r['drone_alarm_s'] is not None]
        print(f"cnn={a.cnn} clf={a.clf} split={a.split}: drone clips with DRONE on the drone {len(hit)}/{len(dr)}"
              f" (median {np.median(hit) if hit else float('nan'):.1f} s); false DRONE tracks: non-drone clips "
              f"{sum(r['false_drone_tracks'] for r in nd)} in {sum(r['tracks'] for r in nd)} tracks "
              f"({sum(r['false_drone_tracks'] > 0 for r in nd)}/{len(nd)} clips), drone clips off-target {sum(r['false_drone_tracks'] for r in dr)}")
        for cls in ('AIRPLANE', 'HELICOPTER', 'BIRD'):
            rr = [r for r in nd if r['cls'] == cls]
            print(f"  {cls}: false DRONE in {sum(r['false_drone_tracks'] > 0 for r in rr)}/{len(rr)} clips")
        if a.out:
            pickle.dump(R, open(a.out, 'wb'))


if __name__ == '__main__':
    main()
