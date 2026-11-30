"""EDTH 2026 Challenge 1 tracking sequences through the image-plane tail (dronetrack.mot2d), scored by the organisers.

    python scripts/eval/cuas_c1_mot2d.py /path/to/challenge-1-cuas-tracking --out runs/c1_mot2d [--hires]

Per clip: the shipped detector runs frame by frame exactly as in Pipeline.process(); every detection gets an object
box (dronetrack.boxes.object_box); Mot2D links them in the image plane, compensating the camera shift the detector
measures while it is in moving-camera mode; after the clip, finalize() keeps the tracks the pipeline itself showed
as an object at some point (Pipeline.objects() with tentative=True, minus the quiet levels: the 3D tracker and its
track classifier are the judge), reports each from its first detection, fills gaps and smooths centre and size.
With --select moving (the default) a second pass over the video adds the tracks whose box content moves against
its surroundings above the skyline (boxes.track_motion, Mot2D.moving_part: extended objects only, cut to the
stretch where that holds), and tracks that keep their distance while their boxes touch become one
(Mot2D.merge_comoving).
pred_mot/seq_000N.txt is written for all 8 clips (seq 5-8 have no public labels: those files are the submission),
then starter-kit/evaluate_submissions.py scores the valid split, all together and one clip at a time.

No ground truth is used to make predictions. seq 1-4 are the only labelled clips, so they are development data
for everything below. Chosen while looking at their scores or at per-track diagnostics on them:
  * reporting only tracks the pipeline confirmed (--select confirmed), and for how long: Mot2DConfig.confirm_s = 1 s
    (tried 1, 3, 8, 15, 30, 45, 60 frames; the scores are flat from 30 up, below that clutter tracks the pipeline
    showed briefly come in). Length and hit ratio alone (--select all) let 10 to 20 persistent clutter tracks
    per clip through (tree line, dust, cloud edges), which costs far more false boxes than the target gains.
  * Mot2DConfig.smooth_s = 0.1 s (tried 0, 0.1, 0.17, 0.3, 0.6): longer centre smoothing lowered IoU on the 7 px
    drone, because the summed camera shift the smoothing works in is itself noisy.
  * Mot2DConfig.large_share = 0.75: the share of a track's detections with a grown object box above which the
    object box is reported instead of the blob. Helicopter and airplane tracks were at 0.87 to 1.0, the drone
    over the tree line at 0.56 (object_box runs into the trees there), the drone in the sky at 0.08.
  * Mot2DConfig.min_box_px = 3 (a point target's footprint at the 480 px working width) was compared to 0, 2, 4.
  * --select moving: developed on seq 1 and 3, then run on seq 2 and 4, then checked by eye on seq 5-8. Removed on
    the way: a rule for point targets (steady drift against the stabilised frame and the local texture, 6 times
    the scatter) found the seq 3 drone but wrote parallax clutter on seq 4 with --hires (MOTA 0.53 -> -1.05, limited
    to open sky -0.22); the camera shift as the reference where a box has no texture around it wrote power lines
    on seq 6; without the skyline condition the operator's own gun barrel was written on seq 7. What is left adds
    one track on seq 1 and nothing elsewhere. Not swept: the 1 s of moving content (confirm_s reused), the
    half-pixel floor and the 15 px LK window in boxes.box_motion.
Set from the setup, not fitted: gate 4 px + 1 px per missed frame at the working width (detector centre noise is
about 1 px), half the box side on top (a large aircraft is detected on its parts), coast 1 s, minimum track
length 1 s and hit ratio 0.25, size median over 1 s. Their defaults were not swept (coast 2 s was tried once).
--cnn takes another candidate CNN; the experimental cnn_c1_A.onnx (not published) was fine-tuned on seq 1-4, so its
numbers on these clips are in-sample.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import dronetrack as dt
from dronetrack.boxes import object_box, track_motion
from dronetrack.mot2d import Mot2D, Mot2DConfig, merge_contained

QUIET = {'ground_object', 'thrown_object', 'background_clutter'}     # levels the console does not draw either


def detect(video: Path, hires: bool = False, cnn_path: str | None = None) -> dict:
    """Run the detector over a clip. Per frame: rows u, v, score, blob w, h, object box x, y, w, h (full-res px),
    the camera shift since the previous frame (zero unless the detector is in moving mode) and the pixel positions
    of the objects the pipeline shows."""
    cap = cv2.VideoCapture(str(video))
    W, H, fps = int(cap.get(3)), int(cap.get(4)), cap.get(5) or 30.0
    kw = dict(tentative=True, hires=hires)
    if cnn_path:
        kw['cnn_path'] = cnn_path
    pipe = dt.Pipeline.single_camera(W, H, **kw)
    det = pipe.detectors[0]
    frames, shifts, shown, f = [], [], [], 0
    while True:
        ok, im = cap.read()
        if not ok:
            break
        t = f / fps
        grey = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        out = pipe.camera_side(0, t, im, dt.rois_for(pipe.tracker, pipe.cams[0]))   # the two halves of process()
        pipe.fuse(0, t, out)
        at = out['attrs']
        rows = []
        for k, ((u, v), sc) in enumerate(zip(out['pts'], out['scores'])):
            bw, bh = (max(float(at[k][2]), 1.0), max(float(at[k][3]), 1.0)) if at is not None else (6.0, 6.0)
            rows.append([float(u), float(v), float(sc), bw, bh, *map(float, object_box(grey, float(u), float(v), (bw, bh)))])
        frames.append(rows)
        d = getattr(det, 'last_shift_vec', None) if getattr(det, 'moving', False) else None
        shifts.append([float(d[0] / det.s), float(d[1] / det.s)] if d is not None else [0.0, 0.0])
        px = [o['per_camera'][0]['pixel'] for o in pipe.objects(t) if o['level'] not in QUIET]
        shown.append([[float(p[0]), float(p[1])] for p in px if p is not None])
        f += 1
    return dict(W=W, H=H, fps=fps, frames=frames, shifts=shifts, shown=shown)


def greys(video: Path):
    cap = cv2.VideoCapture(str(video))
    while True:
        ok, im = cap.read()
        if not ok:
            return
        yield cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)


def track(d: dict, select: str = 'confirmed', video: Path | None = None, **cfg):
    """Detections of one clip -> reported tracks (dronetrack.mot2d.Track2DOut). select='moving' reads the video again."""
    trk = Mot2D(Mot2DConfig(fps=d['fps'], width=d['W'], **cfg))
    for rows, shift in zip(d['frames'], d['shifts']):
        trk.step(merge_contained(rows), shift)
    if select != 'moving':
        return trk.finalize(d['shown'] if select == 'confirmed' else None)
    every, shown = trk.finalize(), {t.id for t in trk.finalize(d['shown'])}
    motion = track_motion(greys(video), [t for t in every if t.id not in shown], 16.0 * trk.k)
    parts = [t if t.id in shown else trk.moving_part(t, motion[t.id]) for t in every]
    return trk.merge_comoving([t for t in parts if t is not None])


def write_mot(tracks, d: dict, path: Path) -> int:
    """MOT lines frame,id,x,y,w,h,conf,-1,-1,-1 (1-based frames), boxes cut at the image border. Returns the count."""
    lines = []
    for tr in tracks:
        for f, (cx, cy), (w, h) in zip(tr.frames, tr.xy, tr.wh):
            x0, y0, x1, y1 = max(cx - w / 2, 0.0), max(cy - h / 2, 0.0), min(cx + w / 2, d['W']), min(cy + h / 2, d['H'])
            if x1 - x0 >= 1 and y1 - y0 >= 1:
                lines.append((int(f) + 1, f'{int(f) + 1},{tr.id},{x0:.2f},{y0:.2f},{x1 - x0:.2f},{y1 - y0:.2f},{tr.score:.3f},-1,-1,-1'))
    path.write_text(''.join(l + '\n' for _, l in sorted(lines, key=lambda a: a[0])))
    return len(lines)


def scorer(root: Path, pred: Path) -> dict:
    r = subprocess.run([sys.executable, str(root / 'starter-kit' / 'evaluate_submissions.py'), 'mot', '--gt-dir',
                        str(root / 'tracking_eval'), '--pred-dir', str(pred), '--split', 'valid'], capture_output=True, text=True)
    try:
        return json.loads(r.stdout[r.stdout.index('{'):])
    except Exception:
        return {'error': (r.stdout + r.stderr)[-300:]}


def score_all(root: Path, pred: Path, man: dict, counts: dict) -> dict:
    """The organisers' numbers over the valid split, and per clip: the scorer is given a folder in which the other
    clips are empty, and the clip's own MOTA / IDF1 / continuity follow from its totals (the other clips then
    contribute only their missed ground-truth boxes)."""
    valid = [s for s, m in sorted(man.items()) if m['split'] == 'valid']
    res = dict(combined=scorer(root, pred), clips={})
    total = sum(man[s]['gt_boxes'] for s in valid)
    for s in valid:
        one = pred.parent / 'one_clip'
        one.mkdir(exist_ok=True)
        for t in valid:
            (one / f'{t}.txt').write_text((pred / f'{t}.txt').read_text() if t == s else '')
        r = scorer(root, one)
        if 'error' in r:
            res['clips'][s] = r
            continue
        n, npred = man[s]['gt_boxes'], counts[s]
        idtp = r['IDF1'] * (total + npred) / 2
        res['clips'][s] = dict(MOTA=round(1 - (total * (1 - r['MOTA']) - (total - n)) / n, 3), IDF1=round(2 * idtp / (n + npred), 3),
                               track_continuity=round(r['track_continuity'] * len(valid), 3), id_switches=r['id_switches'],
                               gt_boxes=n, pred_boxes=npred)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root', help='challenge-1-cuas-tracking folder')
    ap.add_argument('--out', default='runs/c1_mot2d')
    ap.add_argument('--hires', action='store_true', help='the experimental full-resolution front end')
    ap.add_argument('--cnn', default=None, help='another candidate CNN (.onnx) instead of the shipped one')
    ap.add_argument('--select', default='moving', choices=['moving', 'confirmed', 'all'],
                    help="confirmed: only tracks the pipeline showed as an object; moving: those and extended objects above "
                         "the skyline whose content moves against its surroundings; all: every track that passes length and hit ratio")
    ap.add_argument('--reuse', action='store_true', help='reuse the detections cached in <out>/dets by an earlier run')
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    man = {s['sequence']: s for s in json.load(open(root / 'tracking_eval' / 'sequences_manifest.json'))['sequences']}
    pred, cache = out / 'pred_mot', out / 'dets'
    pred.mkdir(parents=True, exist_ok=True); cache.mkdir(exist_ok=True)
    counts, rows = {}, {}
    for seq in sorted(man):
        cp, video = cache / f'{seq}.json', root / 'tracking_eval' / seq / 'video.mp4'
        if a.reuse and cp.exists():
            d = json.load(open(cp))
        else:
            d = detect(video, a.hires, a.cnn)
            json.dump(d, open(cp, 'w'))
        tracks = track(d, a.select, video)
        counts[seq] = write_mot(tracks, d, pred / f'{seq}.txt')
        rows[seq] = dict(frames=len(d['frames']), detections=sum(len(r) for r in d['frames']), moving_frames=sum(1 for s in d['shifts'] if any(s)),
                         shown_frames=sum(1 for s in d['shown'] if s), tracks=len(tracks), large=sum(t.large for t in tracks), boxes=counts[seq])
        print(seq, json.dumps(rows[seq]), flush=True)
    res = score_all(root, pred, man, counts)
    res['run'] = rows; res['args'] = dict(hires=a.hires, cnn=a.cnn, select=a.select)
    json.dump(res, open(out / 'summary.json', 'w'), indent=1)
    print('organisers scorer, valid split:', json.dumps(res['combined']))
    for s, r in res['clips'].items():
        print(' ', s, json.dumps(r))


if __name__ == '__main__':
    main()
