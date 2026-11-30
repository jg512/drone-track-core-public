"""Benchmark dronetrack, frozen, on the EDTH 2026 Challenge 1 tracking sequences (C-UAS, one camera each).

    python scripts/eval/cuas_c1_eval.py /path/to/challenge-1-cuas-tracking --out runs/cuas_c1

Nothing is tuned here: the library runs with its shipped settings in the modes listed in MODES (--modes).
Run 0 (library at 9a8d937, before any change) used 'fixed' and 'moving', chosen before looking at any result.

What is scored. dronetrack outputs a point per track, not a box, and no airplane/helicopter class, so:
  * point scoring (ours): a ground-truth box counts as found in a frame if a shown track's point lies inside the box,
    grown on every side by half its longer edge (at least 10 px). "Shown" = the tracks the operator console and
    examples/run_on_video.py draw (every level except ground_object, thrown_object, background_clutter).
    Per sequence: recall, false shown tracks per frame, ID switches, IDF1 (one GT object per sequence: the track id
    that covers the most frames is the match), longest unbroken run, first frame found, highest level reached.
  * the organisers' scorer (starter-kit/evaluate_submissions.py, IoU 0.5) on MOT files where each point becomes a box
    of the detector's own blob width/height from the track's latest detection (no ground truth used), or a 24 px
    square at the 480 px working width when there is none (tentative tracks). Blob extents come from the motion x
    contrast map, so they are only roughly the object's box; reported so the numbers sit next to the starter kit's.
Only seq_0001-0004 have public labels; seq_0005-0008 are run (timing, what is shown) but not scored.
"""
import argparse
import json
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import dronetrack as dt

QUIET = {'ground_object', 'thrown_object', 'background_clutter'}
OBJECT_BOX = '--object-box' in sys.argv or False   # boxes from dronetrack.boxes.object_box instead of the blob
ORDER = ['unconfirmed_object', 'flying_object', 'WATCH', 'possible_drone', 'DRONE_single', 'DRONE']


MODES = {
    'fixed': dict(),                                   # run 0 used this with the library at 9a8d937
    'moving': dict(moving_camera=True),
    'hires': dict(hires=True, tentative=True),         # experimental front end + tentative display (shown tracks)
    'default_tentative': dict(tentative=True),
}


def run(video: Path, mode: str):
    cap = cv2.VideoCapture(str(video))
    W, H, fps = int(cap.get(3)), int(cap.get(4)), cap.get(5) or 30.0
    pipe = dt.Pipeline.single_camera(W, H, **MODES[mode])
    frames, ms, f = [], [], 0
    while True:
        ok, im = cap.read()
        if not ok:
            break
        t = f / fps
        grey = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if OBJECT_BOX else None
        t0 = time.perf_counter()
        pipe.process(0, t, im)
        objs = pipe.objects(t)
        ms.append((time.perf_counter() - t0) * 1000)
        shown = []
        trs = {tr.id: tr for tr in pipe.tracker.tracks}
        for o in objs:
            px = o['per_camera'][0]['pixel']
            if px is None or o['level'] in QUIET:
                continue
            # box size: the detector's own blob width/height (full-res px) from the track's latest detection
            vh = getattr(trs.get(o['id']), 'view_hist', {}).get(0) if o['id'] in trs else None
            wh = (float(vh[-1][4][2]), float(vh[-1][4][3])) if vh and vh[-1][4] is not None else None
            box = None
            if OBJECT_BOX:
                from dronetrack.boxes import object_box
                box = object_box(grey, float(px[0]), float(px[1]), wh)
            shown.append(dict(id=int(o['id']), x=float(px[0]), y=float(px[1]), level=o['level'], wh=wh, box=box))
        frames.append(shown)
        f += 1
    return dict(W=W, H=H, fps=fps, frames=frames, ms=ms)


def load_gt(path: Path):
    gt = defaultdict(list)
    for line in path.read_text().splitlines():
        p = line.split(',')
        gt[int(p[0])].append((int(p[1]), *map(float, p[2:6])))
    return gt


def score(res, gt):
    n = len(res['frames'])
    hits, fp, matched_ids = 0, 0, []
    gt_frames = 0
    for f in range(1, n + 1):
        shown = res['frames'][f - 1]
        used = set()
        for gid, x, y, w, h in gt.get(f, []):
            gt_frames += 1
            m = max(0.5 * max(w, h), 10.0)
            cand = [o for o in shown if x - m <= o['x'] <= x + w + m and y - m <= o['y'] <= y + h + m]
            if cand:
                cx, cy = x + w / 2, y + h / 2
                best = min(cand, key=lambda o: (o['x'] - cx) ** 2 + (o['y'] - cy) ** 2)
                used.add(best['id'])
                hits += 1
                matched_ids.append((f, best['id']))
            else:
                matched_ids.append((f, None))
        fp += sum(1 for o in shown if o['id'] not in used)
    ids = [i for _, i in matched_ids if i is not None]
    sw = sum(1 for a, b in zip(ids, ids[1:]) if a != b)
    best_id, idtp = (Counter(ids).most_common(1)[0] if ids else (None, 0))
    n_pred = sum(len(fr) for fr in res['frames'])
    idf1 = 2 * idtp / (gt_frames + n_pred) if gt_frames + n_pred else 0.0
    run_, longest = 0, 0
    for _, i in matched_ids:
        run_ = run_ + 1 if i is not None else 0
        longest = max(longest, run_)
    first = next((f for f, i in matched_ids if i is not None), None)
    lv = [o['level'] for fr in res['frames'] for o in fr if o['id'] in set(ids)]
    top = max(lv, key=lambda l: ORDER.index(l) if l in ORDER else -1) if lv else None
    return dict(gt_frames=gt_frames, recall=hits / gt_frames if gt_frames else None, false_per_frame=fp / n,
                id_switches=sw, idf1=idf1, longest_run_frac=longest / gt_frames if gt_frames else None,
                first_frame=first, highest_level=top, ids_on_target=len(set(ids)))


def write_mot(res, path: Path):
    s = 24 * res['W'] / 480.0
    with open(path, 'w') as fh:
        for f, fr in enumerate(res['frames'], 1):
            for o in fr:
                if o.get('box') is not None:
                    bx, by, w, h = o['box']
                    fh.write(f"{f},{o['id']},{bx:.1f},{by:.1f},{max(w, 4.0):.1f},{max(h, 4.0):.1f},1,-1,-1,-1\n"); continue
                w, h = o.get('wh') or (s, s)
                w, h = max(w, 4.0), max(h, 4.0)
                fh.write(f"{f},{o['id']},{o['x'] - w / 2:.1f},{o['y'] - h / 2:.1f},{w:.1f},{h:.1f},1,-1,-1,-1\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root', help='challenge-1-cuas-tracking folder')
    ap.add_argument('--out', default='runs/cuas_c1')
    ap.add_argument('--modes', default='fixed,moving', help='comma list of: ' + ', '.join(MODES))
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    man = {s['sequence']: s for s in json.load(open(root / 'tracking_eval' / 'sequences_manifest.json'))['sequences']}
    table = {}
    for mode in a.modes.split(','):
        mot = out / mode / 'pred_mot'
        mot.mkdir(parents=True, exist_ok=True)
        for seq, info in sorted(man.items()):
            res = run(root / 'tracking_eval' / seq / 'video.mp4', mode)
            json.dump(res, open(out / mode / f'{seq}.json', 'w'))
            write_mot(res, mot / f'{seq}.txt')
            gtp = root / 'tracking_eval' / seq / 'gt' / 'gt.txt'
            row = dict(split=info['split'], size=f"{res['W']}x{res['H']}", classes=info.get('classes'),
                       ms_median=float(np.median(res['ms'][3:])), shown_per_frame=float(np.mean([len(f) for f in res['frames']])))
            if gtp.exists():
                row.update(score(res, load_gt(gtp)))
            table[f'{mode}/{seq}'] = row
            print(mode, seq, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
        r = subprocess.run([sys.executable, str(root / 'starter-kit' / 'evaluate_submissions.py'), 'mot',
                            '--gt-dir', str(root / 'tracking_eval'), '--pred-dir', str(mot), '--split', 'valid'],
                           capture_output=True, text=True)
        print(mode, 'organisers scorer:', r.stdout.strip() or r.stderr.strip()[-500:], flush=True)
        table[f'{mode}/official'] = r.stdout.strip() or r.stderr.strip()[-500:]
    json.dump(table, open(out / 'summary.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
