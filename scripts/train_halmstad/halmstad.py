"""Halmstad drone detection dataset (Svanstrom et al.; github.com/DroneDetectionThesis/Drone-detection-dataset,
"free to download, use and edit"): visible clips, per-frame boxes (pip install mcos-decoder), and the split used
here. The dataset lists no recording sessions, so a "session" is a block of 10 consecutive clip numbers within a
class (clips were numbered in recording order); per class, the 20 % of blocks (at least one) with the smallest hash
of their name are locked away and scored once; fixed before any run."""
import hashlib, os
from pathlib import Path

ROOT = Path(os.environ.get('HALMSTAD', '/home/claude/dronedetectionthesis/drone-detection-dataset')) / 'Data' / 'Video_V'
CLASSES = ('DRONE', 'AIRPLANE', 'HELICOPTER', 'BIRD')


def clips():
    out = []
    for v in sorted(ROOT.glob('V_*.mp4')):
        cls, num = v.stem.split('_')[1], int(v.stem.split('_')[2])
        lab = v.with_name(v.stem + '_LABELS.mat')
        if cls in CLASSES and lab.exists():
            block = f'{cls}_{(num - 1) // 10}'
            out.append(dict(video=str(v), labels=str(lab), cls=cls, num=num, block=block))
    h = lambda b: int(hashlib.sha1(b.encode()).hexdigest(), 16)
    for cls in CLASSES:
        blocks = sorted({c['block'] for c in out if c['cls'] == cls}, key=h)
        lock = set(blocks[:max(1, round(0.2 * len(blocks)))])
        for c in out:
            if c['cls'] == cls:
                c['split'] = 'lock' if c['block'] in lock else 'dev'
    return out


def boxes(clip):
    from mcos_decoder import load_groundtruth
    return load_groundtruth(clip['labels'])          # list over frames of (x, y, w, h) or None


if __name__ == '__main__':
    from collections import Counter
    C = clips(); print(len(C), 'clips'); print(Counter((c['cls'], c['split']) for c in C))
