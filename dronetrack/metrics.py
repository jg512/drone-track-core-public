"""3D tracking metrics: CLEAR-MOT (MOTA, IDSW), IDF1, HOTA (distance similarity), RMSE.
Inputs per evaluation time: gt ids/positions and predicted ids/positions."""
from __future__ import annotations
import numpy as np
from scipy.optimize import linear_sum_assignment


def evaluate(frames, dist_thr=2.0, dist_fn=None):
    """frames: list of (gt_ids, gt_pos(N,3), pr_ids, pr_pos(M,3)).
    dist_thr: match threshold (same units as dist_fn; metres by default)."""
    dist_fn = dist_fn or (lambda a, b: np.linalg.norm(a[:, None] - b[None], axis=2))
    # ---------------- CLEAR MOT + IDF1 at a single threshold ----------------
    n_gt = n_pr = fp = fn = idsw = tp = 0
    last = {}
    err = []
    pair_counts = {}
    gt_count, pr_count = {}, {}
    for g_ids, g_pos, p_ids, p_pos in frames:
        n_gt += len(g_ids); n_pr += len(p_ids)
        for g in g_ids: gt_count[g] = gt_count.get(g, 0) + 1
        for p in p_ids: pr_count[p] = pr_count.get(p, 0) + 1
        if len(g_ids) and len(p_ids):
            D = dist_fn(np.asarray(g_pos), np.asarray(p_pos))
            for gi, g in enumerate(g_ids):
                for pi, p in enumerate(p_ids):
                    if D[gi, pi] < dist_thr:
                        pair_counts[(g, p)] = pair_counts.get((g, p), 0) + 1
            # prefer keeping previous matches (CLEAR MOT)
            C = D.copy()
            for gi, g in enumerate(g_ids):
                if g in last and last[g] in p_ids:
                    pi = list(p_ids).index(last[g])
                    if D[gi, pi] < dist_thr:
                        C[gi, pi] -= 1e3
            C[D >= dist_thr] = 1e9
            ri, ci = linear_sum_assignment(C)
            m = [(r, c) for r, c in zip(ri, ci) if D[r, c] < dist_thr]
        else:
            m = []
        tp += len(m)
        fn += len(g_ids) - len(m)
        fp += len(p_ids) - len(m)
        for r, c in m:
            g, p = g_ids[r], p_ids[c]
            if g in last and last[g] != p:
                idsw += 1
            last[g] = p
            err.append(D[r, c])
    mota = 1 - (fn + fp + idsw) / max(n_gt, 1)
    # IDF1
    gts = sorted(gt_count); prs = sorted(pr_count)
    if gts and prs:
        M = np.zeros((len(gts), len(prs)))
        gi = {g: i for i, g in enumerate(gts)}; pi = {p: i for i, p in enumerate(prs)}
        for (g, p), c in pair_counts.items():
            M[gi[g], pi[p]] = c
        r, c = linear_sum_assignment(-M)
        idtp = M[r, c].sum()
    else:
        idtp = 0
    idf1 = 2 * idtp / max(n_gt + n_pr, 1)
    # ---------------- HOTA ----------------
    alphas = np.arange(0.05, 0.96, 0.05)
    hotas, detas, assas = [], [], []
    for a in alphas:
        TP = FN = FP = 0
        matches = []
        for f, (g_ids, g_pos, p_ids, p_pos) in enumerate(frames):
            if len(g_ids) and len(p_ids):
                S = np.maximum(0, 1 - dist_fn(np.asarray(g_pos), np.asarray(p_pos)) / dist_thr)
                ri, ci = linear_sum_assignment(-S)
                mm = [(g_ids[r], p_ids[c]) for r, c in zip(ri, ci) if S[r, c] >= a and S[r, c] > 0]
            else:
                mm = []
            TP += len(mm); FN += len(g_ids) - len(mm); FP += len(p_ids) - len(mm)
            matches.extend(mm)
        deta = TP / max(TP + FN + FP, 1)
        if TP:
            pc = {}
            for g, p in matches:
                pc[(g, p)] = pc.get((g, p), 0) + 1
            gm = {}; pm = {}
            for (g, p), c in pc.items():
                gm[g] = gm.get(g, 0) + c; pm[p] = pm.get(p, 0) + c
            A = 0.0
            for (g, p), c in pc.items():
                # TPA = c; FNA = gt frames of g not matched to p; FPA = pred frames of p not matched to g
                A += c * c / (gt_count[g] + pr_count[p] - c)
            assa = A / TP
        else:
            assa = 0.0
        hotas.append(np.sqrt(deta * assa)); detas.append(deta); assas.append(assa)
    return dict(HOTA=float(np.mean(hotas)), DetA=float(np.mean(detas)), AssA=float(np.mean(assas)),
                MOTA=float(mota), IDF1=float(idf1), IDSW=int(idsw), FP=int(fp), FN=int(fn),
                RMSE=float(np.sqrt(np.mean(np.square(err)))) if err else float('nan'),
                P95Err=float(np.percentile(err, 95)) if err else float('nan'),
                cov05=float(np.sum(np.array(err) < 0.5) / max(n_gt, 1)) if err else 0.0,
                cov10=float(np.sum(np.array(err) < 1.0) / max(n_gt, 1)) if err else 0.0,
                MedErr=float(np.median(err)) if err else float('nan'), GT=int(n_gt))
