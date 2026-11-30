"""Offline MOT export for the organisers' scorer (EDTH 2026 Challenge 1), labelled "offline export with back-fill".

    python scripts/eval/cuas_c1_mot_export.py /path/to/challenge-1-cuas-tracking --out runs/cuas_c1_mot [--hires]

Unlike scripts/eval/cuas_c1_eval.py (what the operator sees live), this writes what a tracker would report after the
clip: only tracks the tracker confirmed (its own confirmation rule, nothing new), each back-filled to its first
detection (the 2D tracklet it grew from included), one box per detection of the track. Box = the detector's blob
width/height for that detection (full-resolution px), at least 6 px. Parameters were fixed before the single scorer
run; nothing here touches the detector or the alarms. Only seq 1-4 have labels.
"""
import argparse, json, subprocess, sys
from pathlib import Path
import cv2
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import dronetrack as dt

MIN_BOX = 6.0


def export(video: Path, kw: dict):
    cap = cv2.VideoCapture(str(video)); W, H, fps = int(cap.get(3)), int(cap.get(4)), cap.get(5) or 30.0
    pipe = dt.Pipeline.single_camera(W, H, **kw)
    confirmed, rows = set(), {}                     # track id -> {frame: (u, v, w, h)}
    f = 0

    def take(tid, hist):
        d = rows.setdefault(tid, {})
        for r in hist:
            fr = int(round(r[0] * fps)) + 1
            a = r[4] if len(r) > 4 else None
            w, h = (float(a[2]), float(a[3])) if a is not None else (MIN_BOX, MIN_BOX)
            d.setdefault(fr, (float(r[1]), float(r[2]), max(w, MIN_BOX), max(h, MIN_BOX)))

    while True:
        ok, im = cap.read()
        if not ok:
            break
        pipe.process(0, f / fps, im); f += 1
        for tr in pipe.tracker.tracks:
            if tr.confirmed and tr.id > 0:
                confirmed.add(tr.id)
            if tr.id in confirmed:
                take(tr.id, getattr(tr, 'view_hist', {}).get(0, []))
        for tl in pipe.tracker.tracklets.get(0, []):
            if tl.owner is not None:
                take(int(tl.owner), [(r[0], r[1], r[2], r[3]) for r in tl.hist])
    return {k: v for k, v in rows.items() if k in confirmed}, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root'); ap.add_argument('--out', default='runs/cuas_c1_mot'); ap.add_argument('--hires', action='store_true')
    a = ap.parse_args(); root = Path(a.root); out = Path(a.out) / ('hires' if a.hires else 'default') / 'pred_mot'
    out.mkdir(parents=True, exist_ok=True)
    kw = dict(hires=True) if a.hires else {}
    man = json.load(open(root / 'tracking_eval' / 'sequences_manifest.json'))['sequences']
    for s in man:
        tracks, n = export(root / 'tracking_eval' / s['sequence'] / 'video.mp4', kw)
        with open(out / f"{s['sequence']}.txt", 'w') as fh:
            for tid, d in sorted(tracks.items()):
                for fr, (u, v, w, h) in sorted(d.items()):
                    if 1 <= fr <= n:
                        fh.write(f"{fr},{tid},{u - w / 2:.1f},{v - h / 2:.1f},{w:.1f},{h:.1f},1,-1,-1,-1\n")
        print(s['sequence'], len(tracks), 'confirmed tracks', flush=True)
    r = subprocess.run([sys.executable, str(root / 'starter-kit' / 'evaluate_submissions.py'), 'mot', '--gt-dir',
                        str(root / 'tracking_eval'), '--pred-dir', str(out), '--split', 'valid'], capture_output=True, text=True)
    print('organisers scorer (offline export with back-fill):', r.stdout.strip() or r.stderr.strip()[-600:])


if __name__ == '__main__':
    main()
