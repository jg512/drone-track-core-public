"""Commissioning-time camera-geometry check: given calibrated cameras and sample 3D points of the
area to protect (e.g. the commissioning flight's track, or a grid), report how much of it is seen by
>= 2 cameras with a usable triangulation angle. Warns when 3D localisation / identity will be weak."""
import itertools
import numpy as np


def geometry_report(cams, X, min_angle_deg=10.0, margin=0):
    X = np.atleast_2d(np.asarray(X, float))
    vis = []
    for c in cams:
        px, z = c.project(X)
        vis.append(c.in_view(px, z, margin))
    V = np.array(vis)                                   # (n_cams, N)
    nv = V.sum(0)
    best_ang = np.zeros(len(X))
    for i, j in itertools.combinations(range(len(cams)), 2):
        a = X - cams[i].C; b = X - cams[j].C
        cosang = np.einsum('ij,ij->i', a, b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)
        ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
        both = V[i] & V[j]
        best_ang = np.where(both, np.maximum(best_ang, np.minimum(ang, 180 - ang)), best_ang)
    good = (nv >= 2) & (best_ang >= min_angle_deg)
    rep = dict(frac_seen_any=float((nv >= 1).mean()), frac_2plus=float((nv >= 2).mean()), frac_3plus=float((nv >= 3).mean()),
               frac_good_3d=float(good.mean()), frac_single_only=float((nv == 1).mean()),
               median_best_angle_deg=float(np.median(best_ang[nv >= 2])) if (nv >= 2).any() else 0.0)
    w = []
    if rep['frac_good_3d'] < 0.8:
        w.append('only %.0f%% of the area has >=2 cameras with >=%.0f deg triangulation angle: 3D position and identity '
                 'will be bearing-only/weak elsewhere; add or move a camera' % (100 * rep['frac_good_3d'], min_angle_deg))
    if rep['frac_single_only'] > 0.15:
        w.append('%.0f%% of the area is seen by a single camera only' % (100 * rep['frac_single_only']))
    rep['warnings'] = w
    return rep
