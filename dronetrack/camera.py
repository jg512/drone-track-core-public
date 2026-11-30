"""Pinhole camera model with optional per-frame rotation (pan/tilt heads).

World -> camera:  Xc = R (X - C);  pixel = K [Xc/z] (+ optional radial distortion handled
by undistorting detections before they reach the tracker, so the filter stays pinhole).
Nothing here assumes a number of cameras.
"""
from __future__ import annotations
import numpy as np


class Camera:
    def __init__(self, cam_id, K, R, C, width, height, time_offset=0.0, dist=None):
        self.id = cam_id
        self.K = np.asarray(K, float)
        self.Kinv = np.linalg.inv(self.K)
        self.R = np.asarray(R, float)          # world->camera rotation (can be updated per frame)
        self.C = np.asarray(C, float).reshape(3)  # camera centre in world
        self.w, self.h = int(width), int(height)
        self.time_offset = float(time_offset)  # add to camera timestamps to get world time
        self.dist = None if dist is None else np.asarray(dist, float)

    # ---- geometry -------------------------------------------------------------------
    def set_rotation(self, R):
        """For pan/tilt heads: call with the encoder-derived rotation at capture time."""
        self.R = np.asarray(R, float)

    def project(self, X):
        """X: (...,3) world points -> (...,2) pixels, (...,) depth."""
        Xc = (np.asarray(X) - self.C) @ self.R.T
        z = Xc[..., 2]
        uv = Xc[..., :2] / z[..., None]
        px = uv @ self.K[:2, :2].T + self.K[:2, 2]
        return px, z

    def project_jac(self, X):
        """Pixel projection of one 3D point and its 2x3 Jacobian d(pixel)/dX."""
        Xc = self.R @ (X - self.C)
        x, y, z = Xc
        fx, fy, s = self.K[0, 0], self.K[1, 1], self.K[0, 1]
        cx, cy = self.K[0, 2], self.K[1, 2]
        u, v = x / z, y / z
        px = np.array([fx * u + s * v + cx, fy * v + cy])
        dn = np.array([[1 / z, 0, -x / z**2], [0, 1 / z, -y / z**2]])
        Kp = np.array([[fx, s], [0, fy]])
        J = Kp @ dn @ self.R
        return px, z, J

    def ray(self, px):
        """Unit world-frame direction(s) for pixel(s)."""
        px = np.atleast_2d(px)
        h = np.c_[px, np.ones(len(px))] @ self.Kinv.T
        d = h @ self.R  # R^T h
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def in_view(self, px, z, margin=0):
        return (z > 0) & (px[..., 0] >= -margin) & (px[..., 0] < self.w + margin) & \
               (px[..., 1] >= -margin) & (px[..., 1] < self.h + margin)

    def undistort(self, px):
        """Undistort pixels (OpenCV model) if distortion is given."""
        if self.dist is None or not np.any(self.dist):
            return np.asarray(px, float)
        import cv2
        p = np.asarray(px, float).reshape(-1, 1, 2)
        out = cv2.undistortPoints(p, self.K, self.dist, P=self.K)
        return out.reshape(-1, 2)


def look_at(C, target, up=(0, 0, 1)):
    """World->camera rotation for a camera at C looking at target (z forward, y down)."""
    C, target, up = map(lambda a: np.asarray(a, float), (C, target, up))
    z = target - C
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(z, [0, 1, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z])


def closest_point_rays(origins, dirs):
    """Least-squares point closest to N rays; returns point and per-ray distances."""
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for o, d in zip(origins, dirs):
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ o
    X = np.linalg.lstsq(A, b, rcond=None)[0]
    dists = []
    for o, d in zip(origins, dirs):
        v = X - o
        dists.append(np.linalg.norm(v - (v @ d) * d))
    depths = [(X - o) @ d for o, d in zip(origins, dirs)]
    return X, np.array(dists), np.array(depths)
