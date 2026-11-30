"""Score the leave-one-clip-out CNNs: each labelled clip seq1-4 is run with the model of the fold that never saw it,
and the organisers' scorer runs over the four held-out results together (plus per clip). Also logs the CNN stage:
candidates the detector keeps on / off the target.

    python scripts/train_c1/eval_loco.py /path/to/challenge-1-cuas-tracking --models runs/c1_cnn --out runs/c1_eval
"""
import argparse, json, subprocess, sys, shutil
from pathlib import Path
import cv2, numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts' / 'eval'))
import cuas_c1_eval as E
import dronetrack as dt


def cnn_stage(video, gt, kw):
    cap = cv2.VideoCapture(str(video)); W, H = int(cap.get(3)), int(cap.get(4))
    p = dt.Pipeline.single_camera(W, H, **kw); f = 0; on = off = 0
    while True:
        ok, im = cap.read()
        if not ok:
            break
        f += 1; pts, _ = p.process(0, (f - 1) / 30, im)
        for (u, v) in pts:
            hit = any(x - max(.5 * max(w, h), 10) <= u <= x + w + max(.5 * max(w, h), 10) and
                      y - max(.5 * max(w, h), 10) <= v <= y + h + max(.5 * max(w, h), 10) for _, x, y, w, h in gt.get(f, []))
            on += hit; off += not hit
    return on, off


def scorer(root, pred):
    r = subprocess.run([sys.executable, str(root / 'starter-kit' / 'evaluate_submissions.py'), 'mot', '--gt-dir',
                        str(root / 'tracking_eval'), '--pred-dir', str(pred), '--split', 'valid'], capture_output=True, text=True)
    try:
        return json.loads(r.stdout[r.stdout.index('{'):])
    except Exception:
        return {'error': (r.stdout + r.stderr)[-300:]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('root'); ap.add_argument('--models', default='runs/c1_cnn')
    ap.add_argument('--out', default='runs/c1_eval'); ap.add_argument('--configs', default='base,A_s0,B_s0,C_s0,B_s1')
    ap.add_argument('--modes', default='default,hires')
    ap.add_argument('--object-box', action='store_true'); ap.add_argument('--fast-birth', action='store_true')
    a = ap.parse_args(); root, models, out = Path(a.root), Path(a.models), Path(a.out)
    E.OBJECT_BOX = a.object_box
    if a.fast_birth:
        import dronetrack.tracker as T_; T_.TrackerConfig.single_cam_fast_birth = True
    te = root / 'tracking_eval'; table = {}
    for mode in a.modes.split(','):
        for cfg in a.configs.split(','):
            pred = out / mode / cfg / 'pred_mot'
            if pred.exists(): shutil.rmtree(pred)
            pred.mkdir(parents=True)
            rows = {}
            for s in (1, 2, 3, 4):
                seq = f'seq_{s:04d}'
                kw = dict(hires=True, tentative=True) if mode == 'hires' else {}
                if cfg != 'base':
                    var, seed = cfg.split('_')
                    kw['cnn_path'] = str(models / f'cnn_fold{s}_{var}_{seed}.onnx')
                E.MODES['_x'] = kw
                res = E.run(te / seq / 'video.mp4', '_x')
                E.write_mot(res, pred / f'{seq}.txt')
                gt = E.load_gt(te / seq / 'gt' / 'gt.txt'); sc = E.score(res, gt)
                on, off = cnn_stage(te / seq / 'video.mp4', gt, kw)
                rows[seq] = dict(recall=round(sc['recall'], 3), false_per_frame=round(sc['false_per_frame'], 3), idf1_point=round(sc['idf1'], 3),
                                 cnn_kept_on=on, cnn_kept_off=off)
            # per-clip organiser scores: score each clip alone by giving the scorer a folder with just that clip
            per = {}
            for s in (1, 2, 3, 4):
                one = out / mode / cfg / f'one_{s}'
                if one.exists(): shutil.rmtree(one)
                one.mkdir()
                for t in (1, 2, 3, 4):
                    src = pred / f'seq_{t:04d}.txt'
                    (one / f'seq_{t:04d}.txt').write_text(src.read_text() if t == s else '')
                r = scorer(root, one)
                per[s] = r
            table[f'{mode}/{cfg}'] = dict(combined=scorer(root, pred), clips=rows)
            c = table[f'{mode}/{cfg}']['combined']
            print(mode, cfg, 'combined MOTA %.3f IDF1 %.3f continuity %.3f' % (c.get('MOTA', np.nan), c.get('IDF1', np.nan), c.get('track_continuity', np.nan)),
                  '|', ' '.join(f"{k[-1]}: rec {v['recall']} fp {v['false_per_frame']} cnn {v['cnn_kept_on']}/{v['cnn_kept_off']}" for k, v in rows.items()), flush=True)
    json.dump(table, open(out / 'summary.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
