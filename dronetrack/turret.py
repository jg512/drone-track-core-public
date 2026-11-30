"""Turret / PTZ confirmation camera.

The fixed cameras raise alarms; the turret is slewed to a track (the cue) and has to hold the target so an
operator can look at it. A moving camera breaks motion-based detection (the whole background moves), so the
turret follows the target by appearance: OpenCV's CSRT correlation tracker, seeded from the cue box. When it
reports a failure, the nearest detector candidate within a physical speed limit re-seeds it.

The turret never raises alarms on its own: no turret footage of non-drones was available to check a turret
alarm rule against false alarms.

Measured on 30 held-out Anti-UAV infrared turret clips (cue = ground-truth box in the first visible frame):
target kept in 21/30 clips at full resolution (~20 ms/frame on a desktop CPU), 19/30 at half resolution
(~9 ms/frame). Failures are total losses, not drift.

With an optional deep checker (see deepcheck.py) run every 5th frame: when CSRT reports a failure, the nearest
checker detection re-seeds it; when the box has had no checker detection near it for 3 checks in a row while
the checker does see an object, the turret re-acquires the nearest one. Kept in 27/30 held-out clips.
(Caveat: the dev clips were all kept with and without the checker, so this rule could not be chosen on dev; it
was settled after one earlier held-out run of a re-centring rule that did not help, 21/30.)
"""
from __future__ import annotations
import numpy as np
import cv2


class TurretTracker:
    def __init__(self, downscale: float = 1.0, max_speed_px_s: float = 600.0, fps: float = 25.0,
                 checker=None, check_every: int = 5, check_miss: int = 3):
        """downscale: run the appearance tracker on frames reduced by this factor (2 = 4x cheaper).
        max_speed_px_s: re-seeding limit at ~960 px image width.
        checker: optional DeepChecker (or any callable frame -> (N, >=4) centre x, y, w, h), run every check_every frames."""
        self.ds, self.vmax, self.fps = downscale, max_speed_px_s, fps
        self.checker, self.every, self.miss = checker, check_every, check_miss
        self.trk = None; self.box = None; self.last_ok = None; self.f = 0; self.f_cue = 0; self.unsup = 0

    def _small(self, frame):
        return cv2.resize(frame, None, fx=1 / self.ds, fy=1 / self.ds, interpolation=cv2.INTER_AREA) if self.ds != 1 else frame

    def _init(self, frame, box):
        self.trk = cv2.TrackerCSRT_create(); self.trk.init(self._small(frame), tuple(int(round(v / self.ds)) for v in box))
        self.box = tuple(int(v) for v in box); self.last_ok = self.f

    def cue(self, frame, box):
        """box: (x, y, w, h) in pixels of this turret image, from the fixed-camera track projected into it."""
        self._init(frame, (box[0], box[1], max(box[2], 4), max(box[3], 4))); self.f_cue = self.f; self.unsup = 0

    def update(self, frame, candidates: np.ndarray | None = None):
        """frame: BGR or grey image. candidates: optional (N,2) detector positions for re-seeding.
        Returns (box or None, ok)."""
        self.f += 1
        if self.trk is None:
            return None, False
        ok, b = self.trk.update(self._small(frame))
        Y = self.checker(frame) if (self.checker is not None and (self.f - self.f_cue) % self.every == 0) else np.zeros((0, 4))
        if ok:
            self.box = tuple(int(round(v * self.ds)) for v in b); self.last_ok = self.f
            if len(Y):                       # is the box still supported by the checker?
                c = np.array([self.box[0] + self.box[2] / 2, self.box[1] + self.box[3] / 2]); d = np.hypot(Y[:, 0] - c[0], Y[:, 1] - c[1])
                self.unsup = 0 if d.min() < max(self.box[2], self.box[3], 8) else self.unsup + 1
                if self.unsup >= self.miss:  # lost for several checks in a row: re-acquire the nearest object
                    j = int(np.argmin(d)); w, h = max(int(Y[j, 2]), 4), max(int(Y[j, 3]), 4)
                    self._init(frame, (Y[j, 0] - w / 2, Y[j, 1] - h / 2, w, h)); self.unsup = 0
            return self.box, True
        if len(Y):                           # CSRT failed: re-seed from the nearest checker detection
            c = np.array([self.box[0] + self.box[2] / 2, self.box[1] + self.box[3] / 2]); d = np.hypot(Y[:, 0] - c[0], Y[:, 1] - c[1]); j = int(np.argmin(d))
            W = frame.shape[1]
            if d[j] < self.vmax * W / 960 * (self.f - self.last_ok) / self.fps + 40:
                w, h = max(int(Y[j, 2]), 4), max(int(Y[j, 3]), 4); self._init(frame, (Y[j, 0] - w / 2, Y[j, 1] - h / 2, w, h))
                return self.box, True
        if candidates is not None and len(candidates):
            c = np.array([self.box[0] + self.box[2] / 2, self.box[1] + self.box[3] / 2])
            d = np.hypot(candidates[:, 0] - c[0], candidates[:, 1] - c[1]); j = int(np.argmin(d))
            W = frame.shape[1]; lim = self.vmax * W / 960 * (self.f - self.last_ok) / self.fps + 10
            if d[j] < lim:
                x, y = candidates[j]; self._init(frame, (x - self.box[2] / 2, y - self.box[3] / 2, self.box[2], self.box[3]))
                return self.box, True
        return self.box, False
