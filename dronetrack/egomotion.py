"""Camera ego-motion compensation for swaying cameras (wind, rain, a bumped mount).

At commissioning the camera records a few seconds at rest; from them we build a STATIC-TEXTURE MASK: pixels
with strong spatial structure (terrain, horizon, buildings, tree lines, masts) and little temporal change.
Sky and clouds are excluded because clouds drift and would look like camera rotation.

Every frame, the image shift is measured against the reference using phase correlation restricted to that
mask. The shift is turned into a small camera rotation, and every detection is mapped back into the
calibrated (reference) pointing. The tracker therefore always sees a still camera: its 3D geometry and its 2D
tracklets stay consistent while the real camera swings.

Robustness:
- It never integrates frame-to-frame (no drift).
- Low-confidence matches keep the last good estimate.
- Implausible jumps are rejected.
- A shift beyond `max_shift_frac` of the image raises `needs_recalibration`, so the camera is no longer trusted
  for 3D until re-commissioned.

Independent of the tracked targets, so it cannot be confused with target motion (the failure mode of
track-based online calibration). Assumes the scene is far compared with the camera's own translation,
so an image shift equals a pure rotation (true for wind sway of pole-mounted cameras).
"""
import numpy as np
import cv2


def _rot_from_shift(dx, dy, fx, fy):
    """Rotation of the camera frame that moves the optical-axis image point by (dx, dy) pixels."""
    a = np.array([0.0, 0.0, 1.0])
    b = np.array([dx / fx, dy / fy, 1.0]); b /= np.linalg.norm(b)
    v = np.cross(a, b); s = np.linalg.norm(v); c = float(a @ b)
    if s < 1e-12:
        return np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / s ** 2)


class PointingCompensator:
    def __init__(self, cam, ref_grey, scale=0.25, min_resp=0.15, n_commission=30, max_jump_px=60.0,
                 max_shift_frac=0.15):
        self.cam, self.s, self.min_resp = cam, scale, min_resp
        self.n_commission, self.max_jump = n_commission, max_jump_px
        self.max_shift = max_shift_frac * ref_grey.shape[1]
        self.buf = [self._hp(ref_grey)]
        self.ref = None; self.mask = None
        self.shift = np.zeros(2); self.Rd = np.eye(3)
        self.ok_frac = 1.0; self.needs_recalibration = False; self.n = 0; self.n_ok = 0

    def _hp(self, g):
        sm = cv2.resize(g, None, fx=self.s, fy=self.s, interpolation=cv2.INTER_AREA).astype(np.float32)
        return sm - cv2.GaussianBlur(sm, (0, 0), 6)

    def _commission(self):
        B = np.array(self.buf)
        ref = B.mean(0)
        grad = cv2.magnitude(cv2.Sobel(ref, cv2.CV_32F, 1, 0), cv2.Sobel(ref, cv2.CV_32F, 0, 1))
        tstd = B.std(0)
        static = (grad > np.percentile(grad, 80)) & (tstd < np.percentile(tstd, 50))
        m = cv2.GaussianBlur(cv2.dilate(static.astype(np.float32), np.ones((5, 5), np.float32)), (0, 0), 3)
        if m.mean() < 0.01:                                   # no static structure at all (pure sky): whole image
            m = np.ones_like(m)
        self.mask = m * cv2.createHanningWindow(ref.shape[::-1], cv2.CV_32F)
        self.ref = ref * self.mask

    def update(self, grey):
        h = self._hp(grey)
        if self.ref is None:
            self.buf.append(h)
            if len(self.buf) >= self.n_commission:
                self._commission(); self.buf = None
            return self.shift
        self.n += 1
        (dx, dy), resp = cv2.phaseCorrelate(self.ref, h * self.mask)
        d = np.array([dx, dy]) / self.s
        if resp >= self.min_resp and np.linalg.norm(d - self.shift) < self.max_jump:
            self.shift = d; self.n_ok += 1
        self.ok_frac = self.n_ok / max(self.n, 1)
        self.needs_recalibration = bool(np.linalg.norm(self.shift) > self.max_shift)
        K = self.cam.K
        self.Rd = _rot_from_shift(self.shift[0], self.shift[1], K[0, 0], K[1, 1])
        return self.shift

    def to_reference(self, pts):
        """Undistorted pixels in the current (swayed) view -> pixels in the calibrated reference view."""
        pts = np.asarray(pts, float).reshape(-1, 2)
        if not len(pts):
            return pts
        K = self.cam.K; Ki = np.linalg.inv(K)
        rays = (Ki @ np.c_[pts, np.ones(len(pts))].T).T @ self.Rd
        uv = (K @ rays.T).T
        return uv[:, :2] / uv[:, 2:3]

    def from_reference(self, pts):
        """Pixels in the calibrated reference view -> pixels in the current (swayed) view."""
        pts = np.asarray(pts, float).reshape(-1, 2)
        if not len(pts):
            return pts
        K = self.cam.K; Ki = np.linalg.inv(K)
        rays = (Ki @ np.c_[pts, np.ones(len(pts))].T).T @ self.Rd.T
        uv = (K @ rays.T).T
        return uv[:, :2] / uv[:, 2:3]
