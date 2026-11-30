"""Generic camera commissioning.

1) calibrate_from_flight: the camera position is known (GPS or tape measure), intrinsics known or unknown.
   Solves the rotation, plus optionally the focal length and the time offset, from the system's OWN detections
   of a calibration flight. Needs the drone's log: time, position (local metres or GPS).
   Method: robust 2-point RANSAC on (detection ray <-> direction to the logged drone position), then an
   orthogonal-Procrustes (Kabsch) refinement on the inliers. Clutter, birds and other drones are outliers.
   - Focal length: grid search if not given.
   - Time offset: grid search; the clock offset with the most inliers wins.
2) calibrate_from_landmarks: >= 3 clicked image points with known world positions.
   - Rotation only (Kabsch) if the camera position is known.
   - Otherwise full PnP (>= 4 points).
"""
import numpy as np
import cv2


def kabsch(A, B):
    """R minimising |R a_i - b_i| for unit vectors a_i (camera frame) -> b_i (world frame); returns camera->world."""
    H = A.T @ B
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1, 1, d]) @ U.T


def _rays(px, K, dist):
    und = cv2.undistortPoints(np.asarray(px, float).reshape(-1, 1, 2), K, dist).reshape(-1, 2)
    r = np.c_[und, np.ones(len(und))]
    return r / np.linalg.norm(r, axis=1, keepdims=True)


def _ransac_rotation(rc, wd, t, thr_rad, iters, rng):
    n = len(rc); best_R, best_m = None, -1
    if n < 2:
        return None, 0
    for _ in range(iters):
        i, k = rng.choice(n, 2, replace=False)
        if abs(t[i] - t[k]) < 1.0 or abs(rc[i] @ rc[k]) > 0.9995 or abs(wd[i] @ wd[k]) > 0.9995:
            continue
        R = kabsch(rc[[i, k]], wd[[i, k]])
        err = np.arccos(np.clip(np.einsum('ij,ij->i', rc @ R.T, wd), -1, 1))
        m = int((err < thr_rad).sum())
        if m > best_m:
            best_m, best_R = m, R
    if best_R is None:
        return None, 0
    R = best_R
    for _ in range(5):
        err = np.arccos(np.clip(np.einsum('ij,ij->i', rc @ R.T, wd), -1, 1)); inl = err < thr_rad
        if inl.sum() < 3: break
        R = kabsch(rc[inl], wd[inl])
    err = np.arccos(np.clip(np.einsum('ij,ij->i', rc @ R.T, wd), -1, 1))
    return R, int((err < thr_rad).sum())


def calibrate_from_flight(det_t, det_px, log_t, log_xyz, C, K=None, dist=None, image_size=None,
                          f_grid=None, tau_grid=(0.0,), thr_deg=0.4, iters=1500, seed=0):
    """det_t, det_px: detection times (camera clock) and pixels; log_t, log_xyz: drone log (reference clock, local
    metres). C: camera position. Returns dict(R_cw, K, dist, time_offset, inliers, n, median_err_px)."""
    rng = np.random.default_rng(seed)
    det_t = np.asarray(det_t, float); det_px = np.asarray(det_px, float); C = np.asarray(C, float)
    lenses = []
    if K is not None:
        lenses.append((np.asarray(K, float), np.zeros(5) if dist is None else np.asarray(dist, float)))
    else:
        w, h = image_size
        for f in (f_grid if f_grid is not None else np.geomspace(0.5 * w, 2.5 * w, 33)):
            lenses.append((np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]]), np.zeros(5)))
    best = None
    for tau in tau_grid:
        tt = det_t + tau
        ok = (tt >= log_t[0]) & (tt <= log_t[-1])
        if ok.sum() < 10:
            continue
        X = np.stack([np.interp(tt[ok], log_t, log_xyz[:, k]) for k in range(3)], 1)
        wd = X - C; wd /= np.linalg.norm(wd, axis=1, keepdims=True)
        for Kc, dc in lenses:
            rc = _rays(det_px[ok], Kc, dc)
            R, m = _ransac_rotation(rc, wd, det_t[ok], np.radians(thr_deg), iters if len(lenses) < 4 else iters // 3, rng)
            if R is None:
                continue
            err = np.arccos(np.clip(np.einsum('ij,ij->i', rc @ R.T, wd), -1, 1))
            res = dict(R_cw=R.T, K=Kc, dist=dc, time_offset=float(tau), inliers=m, n=int(ok.sum()),
                       median_err_px=float(np.median(err[err < np.radians(thr_deg)]) * Kc[0, 0]) if m else float('inf'))
            if best is None or (res['inliers'], -res['median_err_px']) > (best['inliers'], -best['median_err_px']):
                best = res
    return best


def calibrate_from_landmarks(px, X, K, dist=None, C=None):
    """px: (N,2) clicked pixels; X: (N,3) world points. Returns R_cw, C, reprojection error (px)."""
    px = np.asarray(px, float); X = np.asarray(X, float); K = np.asarray(K, float)
    dist = np.zeros(5) if dist is None else np.asarray(dist, float)
    if C is not None:
        C = np.asarray(C, float)
        rc = _rays(px, K, dist); wd = X - C; wd /= np.linalg.norm(wd, axis=1, keepdims=True)
        R = kabsch(rc, wd).T
    else:
        ok, rv, tv = cv2.solvePnP(X.reshape(-1, 1, 3), px.reshape(-1, 1, 2), K, dist, flags=cv2.SOLVEPNP_SQPNP)
        R, _ = cv2.Rodrigues(rv); C = (-R.T @ tv).ravel()
    rv, _ = cv2.Rodrigues(R)
    proj, _ = cv2.projectPoints(X.reshape(-1, 1, 3), rv, -R @ C, K, dist)
    err = np.linalg.norm(proj.reshape(-1, 2) - px, axis=1)
    return dict(R_cw=R, C=C, reproj_px=float(np.median(err)), max_px=float(err.max()))
