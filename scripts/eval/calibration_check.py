# Needs the experiment track dumps (Halmstad visible/IR, CDnet dev) produced by the original experiment scripts;
# paths below are from the development machine. Kept here so the numbers in docs/results.md can be traced.
"""Calibration of the window classifier as used by the SPRT: out-of-fold (grouped by clip) predicted log-odds vs the
empirical log likelihood ratio, and the empirical rate at which non-drone tracks cross ln 99 vs Wald's bound."""
import sys, json
sys.path.insert(0, '/home/claude/mvtrack/experiments')
import numpy as np
import eval_sprt as E, far_feats as FF
from eval_false_alarms import make_clf
from sklearn.model_selection import GroupKFold

def windows_ext(tr):
    n = len(tr['f']); out = []
    for s in range(0, n - E.W + 1, E.STRIDE):
        sub = {k: list(tr[k][s:s + E.W]) for k in ('xy', 'p', 'c', 'a', 'f')}
        c0 = max(0, s + E.W - FF.CTX); ctx = {k: list(tr[k][c0:s + E.W]) for k in ('xy', 'p', 'c', 'a', 'f')}
        out.append((s, FF.feat(sub, ctx), float(np.mean(tr['on'][s:s + E.W]))))
    return out
E.windows = windows_ext; E.features = lambda d: FF.feat(d, d)
W = []
for root, sens, tag in (('/home/claude/halm_raw_v4', ('V',), 'halm_V'), ('/home/claude/halm_raw', ('IR',), 'halm_IR'),
                        ('/home/claude/cdnet_raw_dev', ('V',), 'cdnet')):
    T, Wn = E.load(sens, root)
    for w in Wn: w['src'] = tag; w['clip'] = tag + ':' + str(w['clip'])
    W += Wn
    print(tag, len(T), len(Wn), flush=True)
X = np.array([w['x'] for w in W]); y = np.array([w['y'] for w in W]); g = np.array([w['clip'] for w in W])
l = np.zeros(len(y))
for tr, te in GroupKFold(5).split(X, y, g):
    m = make_clf().fit(X[tr], y[tr]); p = np.clip(m.predict_proba(X[te])[:, 1], 1e-6, 1 - 1e-6); l[te] = np.log(p / (1 - p))
# empirical log LR per bin of predicted log-odds (balanced training => predicted log-odds estimates log LR)
edges = np.array([-12, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 12.0])
rows = []
n1, n0 = (y == 1).sum(), (y == 0).sum()
for a, b in zip(edges[:-1], edges[1:]):
    k = (l >= a) & (l < b)
    p1 = ((y == 1) & k).sum() / n1; p0 = ((y == 0) & k).sum() / n0
    if k.sum() >= 30 and p1 > 0 and p0 > 0:
        rows.append(dict(lo=a, hi=b, n=int(k.sum()), pred=float(np.mean(l[k])), emp=float(np.log(p1 / p0))))
# SPRT per track (single view): clip +-4, x0.5, floor -ln99
from collections import defaultdict
seq = defaultdict(list)
for w, li in zip(W, l): seq[(w['clip'], w['tid'])].append((w['s'], li, w['y']))
cross = {0: [0, 0], 1: [0, 0]}
A = np.log(99)
for key, v in seq.items():
    v.sort(); lab = int(np.mean([q[2] for q in v]) >= 0.5); S = 0.0; hit = False
    for _, li, _ in v:
        S = max(S + 0.5 * np.clip(li, -4, 4), -A)
        if S >= A: hit = True; break
    cross[lab][0] += hit; cross[lab][1] += 1
out = dict(bins=rows, nondrone_tracks_crossing_ln99=cross[0], drone_tracks_crossing_ln99=cross[1], n_windows=len(y))
json.dump(out, open('/home/claude/calib/calib.json', 'w'), indent=1); print(json.dumps(out, indent=1))
