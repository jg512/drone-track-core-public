"""Per-camera drone candidate detector.

One instance per camera. Feed it grey frames in order; it returns candidate positions (full-resolution
pixels), a drone score per candidate from the small CNN, and a flag for detections that only exist because
the tracker told us where to look.

Pipeline per frame:
  1. resize to the processing width (default 480 px)
  2. motion x local-contrast map, CFAR threshold, connected components (see detect.py)
  3. candidate selection: point-like blobs and large blobs get separate budgets, a 4x4 grid quota stops
     one busy area from taking every slot, candidates are ranked by local signal-to-clutter
  4. tiny temporal CNN on 24x24 crops of frames t, t-2, t-4 (+ the two differences); large blobs are
     looked at on a coarser scale so they appear about as large as the targets the CNN was trained on
  5. optional cueing: inside the predicted ellipse of a confirmed track the score threshold drops and the
     strongest local response is always proposed (keeps hovering or faint drones that are already tracked)

Low light: when the image noise (robust Laplacian estimate) rises above `night_noise`, consecutive frames
are averaged and a night-trained CNN can be used.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import cv2

from .detect import FusedDetector

CROP = 24
MODELS = Path(__file__).resolve().parent / 'models'


class CameraDetector:
    def __init__(self, scale: float, onnx_path: str | None = None, *, cued: bool = True, stabilize: bool = False,
                 auto_night: bool = False, night_onnx: str | None = None, threshold: float = 0.5,
                 cue_threshold: float = 0.15, legacy: bool = False, ksize: int | None = None, moving_camera: bool = False,
                 auto_moving: bool | str = True, auto_moving_px: float = 0.5, hires: bool | None = None):
        """scale: processing width / input width (e.g. 480 / 1920 = 0.25).
        legacy=True reproduces the older candidate stage (single budget of 15, raw-peak ranking).
        moving_camera=True (PTZ / turret / handheld): camera motion from the median of sparse optical flow
        (exact, robust to moving objects), no static dead zone, burned-in overlay (OSD) masking.
        auto_moving=True: a fixed-camera detector measures the global image shift itself (RANSAC fit to sparse flow
        on a half-size copy, about 1 ms) and switches to the moving-camera mode once the median shift over the last
        15 frames exceeds auto_moving_px (processing-scale pixels per frame), back when the 60-frame median is below
        half of that. A camera on a tripod stays well below; a hand-held or swaying camera does not. The state is
        `moving` (also in Pipeline.camera_modes()). auto_moving='report': measure only; sustained motion sets
        `moving_suspect` instead of switching mode (for calibrated cameras, whose calibration a move invalidates).
        hires (None = automatic: on when the input is more than twice the processing width): the motion and contrast
        maps are built from the full-resolution frame and max/min-pooled down to the processing size, so a target of
        a few full-resolution pixels is not averaged away; the CNN then looks at it on the pyramid level that makes it
        about as large as the targets it was trained on. Everything after the candidate maps is unchanged."""
        self.s = scale; self.cued = cued; self.stabilize = stabilize; self.threshold = threshold
        self.cue_threshold = cue_threshold; self.legacy = legacy
        self.cue_snr = 6.0       # contrast peak / robust local spread needed to keep a hovering (motionless) target
        self.auto_night, self.noise_ema, self.prev_g, self.night, self.night_noise = auto_night, None, None, False, 10.0
        # ~9 px at 480 px width for 1600 px input; capped at 15 px (the ETH 960 px value): small or upscaled video
        # would otherwise get a 40 px top-hat, 20x the cost and no use for small targets
        ks = ksize if ksize is not None else int(min(max(5, round(30 * scale)), 15) // 2 * 2 + 1)
        self.gen = FusedDetector(k=2.5, max_n=15, ksize=ks, stabilize=stabilize)
        if not legacy:
            g = self.gen
            g.big_area = 60 * (max(ks, 3) / 9.0) ** 2; g.grid = 4; g.var_norm = True; g.max_n = 30; g.snr_rank = True; g.k = 3.5
            if g.diff.stab is not None:
                g.diff.stab.deadband = 0.5
        self.hires = False if hires is None else bool(hires)       # opt-in, experimental: see docs/limits.md
        self.pool = max(int(round(1.0 / scale)), 1)
        if self.pool < 2:
            self.hires = False
        self.lag = 2                       # frames between t, t-L, t-2L (motion map and CNN stack); see set_fps
        self.score_map = None              # (xs, ys): monotone map of this CNN's score onto the shipped CNN's scale
        self.fps = None; self.rate_ok = True
        self.full_hist = []; self._gen_h = None; self._second_look = False; self.last_hires = np.zeros(0, bool)
        self.moving = False; self._probe = None; self._shifts = []; self.auto_moving_px = auto_moving_px
        self._static_state = (self.stabilize, self.gen.diff.stab)
        if moving_camera:
            self._engage_moving()
        elif auto_moving and not legacy:
            self._probe = True; self._probe_prev = None
        self.report_only = auto_moving == 'report'; self.moving_suspect = False
        self.hist = []
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(onnx_path or MODELS / 'cnn_detector.onnx'), so, providers=['CPUExecutionProvider'])
        self.sess_night = None
        if auto_night and night_onnx is not False:
            self.sess_night = ort.InferenceSession(str(night_onnx or MODELS / 'cnn_night.onnx'), so, providers=['CPUExecutionProvider'])
        self.last = None            # diagnostics of the last frame

    def _hires_maps(self, G, shape):
        """Full-resolution difference (frames t-2, t-4) and local contrast, pooled to the processing size: max-pool
        for the difference and for the bright-target image, min-pool for the dark-target image, so one or two
        full-resolution pixels survive. Camera motion (if any) comes from the processing-scale stabiliser."""
        k = self.pool; ker = np.ones((k, k), np.uint8); h, w = shape
        self.full_hist.append(G)
        if len(self.full_hist) > 5: self.full_hist.pop(0)
        bright = cv2.resize(cv2.dilate(G, ker), (w, h), interpolation=cv2.INTER_NEAREST).astype(np.float32)
        dark = cv2.resize(cv2.erode(G, ker), (w, h), interpolation=cv2.INTER_NEAREST).astype(np.float32)
        lk = self.gen.lcm.ker
        l = np.maximum(cv2.morphologyEx(bright, cv2.MORPH_TOPHAT, lk), cv2.morphologyEx(dark, cv2.MORPH_BLACKHAT, lk))
        d = None
        if len(self.full_hist) == 5:
            st = self.gen.diff.stab
            for j in (self.lag, 2 * self.lag):
                ref = self.full_hist[-1 - j]
                if st is not None and len(st.off) >= j + 1:
                    sh = (st.off[-1] - st.off[-1 - j]) / self.s
                    if np.hypot(*sh) >= 0.3:
                        M = np.float32([[1, 0, sh[0]], [0, 1, sh[1]]])
                        ref = cv2.warpAffine(ref, M, (G.shape[1], G.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                dj = cv2.absdiff(G, ref)
                d = dj if d is None else cv2.min(d, dj)
            self.full_diff = d
            d = cv2.resize(cv2.dilate(d, ker), (w, h), interpolation=cv2.INTER_NEAREST).astype(np.float32)
            d = cv2.GaussianBlur(d, (3, 3), 0)
        return d, l

    def _hires_extra(self, G, g, pts0, p0, cued0, rois, sess):
        """Additive high-resolution proposals. The processing-scale path above runs unchanged and keeps its own scores
        and blob attributes; candidates from the full-resolution pooled maps are added only where that path kept
        nothing within 2 blob radii, and only if the second (scale-normalised) CNN look keeps them."""
        if self._hm is None or self._hm[0] is None:
            return pts0, p0, cued0
        d, l = self._hm
        if d is None:
            return pts0, p0, cued0
        gh = self._gen_h
        if gh is None:
            from .detect import FusedDetector
            ref = self.gen
            gh = self._gen_h = FusedDetector(k=ref.k, ksize=ref.lcm.ker.shape[0], max_n=ref.max_n)
            for a in ('big_area', 'grid', 'var_norm', 'snr_rank'):
                setattr(gh, a, getattr(ref, a, None))
            class _Shared:                                   # the frame difference is the default path's: not recomputed
                def __init__(s2, src): s2.src = src
                def __call__(s2, img): pass
                @property
                def last_map(s2): return s2.src.diff.last_map
            gh.diff = _Shared(ref)
        gh.override = (d, l)
        cand = gh(g)
        if not len(cand):
            return pts0, p0, cued0
        st = getattr(gh, 'last_stats', None)
        p0s = pts0 * self.s
        new, sizes = [], []
        for k, (x, y) in enumerate(cand[:, :2]):
            r = 2.0 * max(float(np.max(st[k, 1:3])) if st is not None and k < len(st) else 3.0, 3.0) / 2.0
            if len(p0s) and float(np.min(np.hypot(p0s[:, 0] - x, p0s[:, 1] - y))) <= 2 * r:
                continue
            new.append((float(x), float(y))); sizes.append(float(np.max(st[k, 1:3])) if st is not None and k < len(st) else 0.0)
        if not new:
            return pts0, p0, cued0
        self._second_look = True
        try:
            X = self._crops(new, sizes)
        finally:
            self._second_look = False
        p = 1 / (1 + np.exp(-sess.run(None, {'x': X})[0].reshape(-1)))
        P = np.array(new)
        in_roi = np.zeros(len(P), bool)
        for cx, cy, rx, ry, *_ in (rois if self.cued else ()):
            in_roi |= (((P[:, 0] / self.s - cx) / rx) ** 2 + ((P[:, 1] / self.s - cy) / ry) ** 2) <= 1
        keep = (p >= self.threshold) | (in_roi & (p >= self.cue_threshold))
        sel = []
        for i in np.argsort(-p):
            if keep[i] and all(np.hypot(*(P[i] - P[j])) > 6.0 for j in sel): sel.append(i)
        if not sel:
            return pts0, p0, cued0
        sel = np.array(sel, int)
        A = np.zeros((len(sel), 4))
        m = gh.last_map
        for r_, i in enumerate(sel):
            x, y = int(min(max(P[i, 0], 0), m.shape[1] - 1)), int(min(max(P[i, 1], 0), m.shape[0] - 1))
            A[r_, 0] = float(m[y, x]); sz = max(sizes[i], 1.0)
            A[r_, 1:] = np.array([sz * sz, sz, sz]) / np.array([self.s ** 2, self.s, self.s])
        self.last_attrs = np.vstack([self.last_attrs, A]) if len(self.last_attrs) else A
        self.last_hires = np.concatenate([self.last_hires, np.ones(len(sel), bool)])
        return (np.vstack([pts0, P[sel] / self.s]) if len(pts0) else P[sel] / self.s,
                np.concatenate([p0, p[sel]]), np.concatenate([cued0, in_roi[sel] & (p[sel] < self.threshold)]))

    def _engage_moving(self):
        from .detect import Stabilizer
        self.stabilize = True; self.moving = True
        if self.gen.diff.stab is None:
            self.gen.diff.stab = Stabilizer(n=5)
            self.gen.diff.hist = []
        st = self.gen.diff.stab
        st.method = 'lk'; st.s = 0.5; st.deadband = 0.0; self.gen.osd_mask = True

    def set_fps(self, fps: float):
        """The motion map and the CNN look at frames t, t-L, t-2L. The CNN and the classifier were trained and validated
        on cameras running at 25-50 fps with L = 2; at 12-22 fps L = 1 gives about the same spacing in time (15 fps:
        exactly 30 fps with L = 2). Below 12 fps the spacing cannot be matched: rate_ok becomes False."""
        self.fps = float(fps)
        L = 2 if fps >= 22.0 else 1
        self.rate_ok = fps >= 12.0
        if L != self.lag:
            self.lag = L
            self.gen.diff.steps = (L, 2 * L)
            self.gen.diff.hist = []

    def _disengage_moving(self):
        self.stabilize = self._static_state[0]; self.moving = False
        self.gen.diff.stab = self._static_state[1]; self.gen.diff.hist = []; self.gen.osd_mask = False

    def _probe_motion(self, g):
        """Camera motion as the translation of a RANSAC similarity fit to sparse optical flow on a half-size copy:
        moving dust, foliage or targets are outliers, so a fixed camera over a busy scene does not read as moving.
        Latches the moving-camera mode when the 15-frame median exceeds auto_moving_px, releases it when the
        60-frame median falls below half of that."""
        small = cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        prev, self._probe_prev = self._probe_prev, small
        self.last_shift_vec = np.zeros(2)
        sh = 0.0
        if prev is not None:
            # corners relative to the strongest one would let a single high-contrast target (a drone against the
            # sky) suppress every background feature, so take weak corners too, plus a coarse grid of points
            pt = cv2.goodFeaturesToTrack(prev, 200, 0.001, 6)
            h, w = prev.shape
            gx, gy = np.meshgrid(np.linspace(0.05, 0.95, 12) * w, np.linspace(0.05, 0.95, 8) * h)
            grid = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float32)[:, None]
            pt = grid if pt is None else np.vstack([pt.astype(np.float32), grid])
            if pt is not None and len(pt) >= 8:
                q, ok, _ = cv2.calcOpticalFlowPyrLK(prev, small, pt, None, winSize=(15, 15), maxLevel=3)
                P, Q = pt[ok[:, 0] == 1].reshape(-1, 2), q[ok[:, 0] == 1].reshape(-1, 2)
                if len(P) >= 8:
                    M, _ = cv2.estimateAffinePartial2D(P, Q, method=cv2.RANSAC, ransacReprojThreshold=0.5)
                    if M is not None:
                        sh = float(np.hypot(M[0, 2], M[1, 2])) * 2.0
                        self.last_shift_vec = np.array([M[0, 2], M[1, 2]]) * 2.0   # processing px, content motion
        self._shifts.append(sh)
        if len(self._shifts) > 60:
            self._shifts.pop(0)
        if self.report_only:
            if len(self._shifts) >= 15 and float(np.median(self._shifts[-15:])) > self.auto_moving_px:
                self.moving_suspect = True
            elif len(self._shifts) == 60 and float(np.median(self._shifts)) < 0.5 * self.auto_moving_px:
                self.moving_suspect = False
        elif not self.moving and len(self._shifts) >= 15 and float(np.median(self._shifts[-15:])) > self.auto_moving_px:
            self._engage_moving()
        elif self.moving and len(self._shifts) == 60 and float(np.median(self._shifts)) < 0.5 * self.auto_moving_px:
            self._disengage_moving()
        self.last_shift_px = sh

    # ------------------------------------------------------------------------------------------------
    SECOND_LOOK = (4.0, 6.0)   # blob extent (processing px) below which the CNN looks closer, and the size it aims for
                               # (ETH clip at 480 px: drone blobs p10 4, median 6; the CNN scores those ~1.0)

    def _fine_crop(self, x, y, zoom):
        """Frames t, t-2, t-4 around processing-scale point (x, y), cut from the full-resolution history so the
        target appears `zoom` times larger than at the processing scale (24x24 output)."""
        S = CROP / (zoom * self.s)                      # side of the crop in full-resolution pixels
        st = self.gen.diff.stab; X, Y = x / self.s, y / self.s; out = []
        for j in (1, 1 + self.lag, 1 + 2 * self.lag):
            F = self.full_hist[-j]; sx = sy = 0.0
            if st is not None and len(st.off) >= j:
                sh = (st.off[-1] - st.off[-j]) / self.s; sx, sy = -sh[0], -sh[1]
            z = cv2.getRectSubPix(F, (int(round(S)), int(round(S))), (float(X + sx), float(Y + sy)))
            out.append(cv2.resize(z, (CROP, CROP), interpolation=cv2.INTER_AREA).astype(np.int16))
        a, b, c = out
        return np.stack([a, b, c, np.abs(a - b), np.abs(a - c)]).clip(0, 255)

    def _full_extent(self, x, y):
        """Target extent in processing pixels, measured on the full-resolution difference (the pooled maps make small
        blobs look larger than they are): the above-half-maximum region around the strongest pixel near (x, y)."""
        d = getattr(self, 'full_diff', None)
        if d is None:
            return None
        r = 2 * self.pool + 2; X, Y = int(round(x / self.s)), int(round(y / self.s))
        x0, y0 = max(X - r, 0), max(Y - r, 0); w = d[y0:Y + r + 1, x0:X + r + 1]
        if w.size == 0 or int(w.max()) < 4:
            return None
        n, lab, stt, _ = cv2.connectedComponentsWithStats((w >= 0.5 * float(w.max())).astype(np.uint8), connectivity=8)
        k = lab.flat[int(np.argmax(w))]
        return float(max(stt[k, 2], stt[k, 3])) * self.s

    def _crops(self, pts, sizes=None):
        src = self.gen.diff.hist if self.stabilize and len(self.gen.diff.hist) >= 5 else self.hist
        H, W = src[-1].shape; out = []
        lo, aim = self.SECOND_LOOK
        self._fine_idx = []
        for k, (x, y) in enumerate(pts):
            if getattr(self, '_second_look', False) and len(self.full_hist) == 5:
                e = self._full_extent(x, y)
                if e is not None and e < lo:
                    zoom = float(min(aim / max(e, aim / self.pool), self.pool))
                    out.append(self._fine_crop(x, y, zoom)); self._fine_idx.append(k); continue
            f = 1
            if sizes is not None and k < len(sizes):
                f = int(np.clip(np.round(sizes[k] / 8.0), 1, 3))
            S = CROP * f
            if S > min(H, W): f, S = 1, CROP
            hh = S // 2
            x0 = min(max(int(round(x)) - hh, 0), W - S); y0 = min(max(int(round(y)) - hh, 0), H - S)
            L = self.lag; a, b, c = (src[i][y0:y0 + S, x0:x0 + S] for i in (-1, -1 - L, -1 - 2 * L))
            if f > 1:
                a, b, c = (cv2.resize(np.ascontiguousarray(z), (CROP, CROP), interpolation=cv2.INTER_AREA) for z in (a, b, c))
            a, b, c = (z.astype(np.int16) for z in (a, b, c))
            out.append(np.stack([a, b, c, np.abs(a - b), np.abs(a - c)]).clip(0, 255))
        return np.array(out, np.float32) / 255.0

    def __call__(self, grey_full: np.ndarray, rois=()):
        """grey_full: uint8 grey frame. rois: (cx, cy, rx, ry) ellipses in full-res pixels from confirmed tracks.
        Returns (points Nx2 full-res, scores N, cued N bool)."""
        g = cv2.resize(grey_full, None, fx=self.s, fy=self.s, interpolation=cv2.INTER_AREA) if self.s != 1.0 else grey_full
        if self.auto_night:
            lap = cv2.Laplacian(g, cv2.CV_16S, ksize=3)
            sig = 1.4826 * float(np.median(np.abs(lap[::4, ::4]))) / 2.83
            self.noise_ema = sig if self.noise_ema is None else 0.95 * self.noise_ema + 0.05 * sig
            self.night = self.noise_ema > self.night_noise
            g2 = ((g.astype(np.uint16) + self.prev_g) // 2).astype(np.uint8) if self.night and self.prev_g is not None else g
            self.prev_g = g
            self.gen.max_n = (45 if self.night else 30) if not self.legacy else (30 if self.night else 15)
            g = g2
        if self._probe:
            self._probe_motion(g)
        self.hist.append(g)
        if len(self.hist) > 5: self.hist.pop(0)
        self._hm = self._hires_maps(grey_full, g.shape) if self.hires and not self.night else None
        cand = self.gen(g)
        empty = np.zeros((0, 2)), np.zeros(0), np.zeros(0, bool)
        if len(self.hist) < 5:
            return empty
        pts = [tuple(p) for p in cand[:, :2]]; cued_src = [False] * len(pts); cue_snr = {}
        if self.cued and rois:
            m = self.gen.last_map; lc = self.gen.lcm.last_map
            for roi in rois:
                cx, cy, rx, ry = roi[:4]; hover = bool(roi[4]) if len(roi) > 4 else False
                x0, x1 = int(max((cx - rx) * self.s, 0)), int(min((cx + rx) * self.s + 1, g.shape[1]))
                y0, y1 = int(max((cy - ry) * self.s, 0)), int(min((cy + ry) * self.s + 1, g.shape[0]))
                if x1 - x0 < 2 or y1 - y0 < 2: continue
                sub = m[y0:y1, x0:x1]
                if m is not None and sub.size and float(sub.max()) > 0:
                    k = int(np.argmax(sub)); py, px = divmod(k, sub.shape[1])
                    pts.append((x0 + px, y0 + py)); cued_src.append(True)
                # a hovering drone gives no motion signal but keeps its contrast: for tracks that are 3D-confirmed and
                # (almost) not moving, also propose the strongest contrast peak in the predicted area, scored by how much
                # it stands out locally. Only for hovering tracks: otherwise moving tracks get pulled onto static clutter.
                if hover and lc is not None:
                    sl = lc[y0:y1, x0:x1]
                    if sl.size >= 9:
                        k = int(np.argmax(sl)); py, px = divmod(k, sl.shape[1]); med = float(np.median(sl))
                        mad = float(np.median(np.abs(sl - med))) + 1e-3
                        pts.append((x0 + px, y0 + py)); cued_src.append(True)
                        cue_snr[len(pts) - 1] = (float(sl.max()) - med) / (1.4826 * mad)
        if not pts:
            self.last_attrs = np.zeros((0, 4)); self.last_hires = np.zeros(0, bool)
            if self.hires and not self.night:
                sess = self.sess_night if (self.night and self.sess_night is not None) else self.sess
                return self._hires_extra(grey_full, g, np.zeros((0, 2)), np.zeros(0), np.zeros(0, bool), rois, sess)
            return empty
        sizes = None
        st = getattr(self.gen, 'last_stats', None)
        if not self.legacy and st is not None and len(st) == len(cand):
            sizes = np.max(st[:, 1:3], axis=1)
        sess = self.sess_night if (self.night and self.sess_night is not None) else self.sess
        X = self._crops(pts, sizes)
        p = 1 / (1 + np.exp(-sess.run(None, {'x': X})[0].reshape(-1)))

        if getattr(self, 'keep_crops', False):           # for retraining: every candidate crop and where it was
            self.last_all = dict(crops=(X * 255).round().astype(np.uint8), pts=np.array(pts, float) / self.s, p=p)
        pts = np.array(pts, float)
        in_roi = np.zeros(len(pts), bool)
        for cx, cy, rx, ry, *_ in (rois if self.cued else ()):
            in_roi |= (((pts[:, 0] / self.s - cx) / rx) ** 2 + ((pts[:, 1] / self.s - cy) / ry) ** 2) <= 1
        for k, snr in cue_snr.items():
            if snr >= self.cue_snr:                   # stands out clearly inside the predicted area: keep the track alive
                p[k] = max(p[k], self.cue_threshold)
        keep = (p >= self.threshold) | (in_roi & (p >= self.cue_threshold))
        dd = 3.0 if self.legacy else 6.0          # one small object -> one detection (body + rotor blobs merge)
        sel = []
        for i in np.argsort(-p):
            if keep[i] and all(np.hypot(*(pts[i] - pts[j])) > dd for j in sel): sel.append(i)
        sel = np.array(sel, int)
        cued = np.array([cued_src[i] or (in_roi[i] and p[i] < self.threshold) for i in sel], bool)
        self.last = dict(n_candidates=len(cand), night=self.night)
        # per-detection attributes for the track classifier: map contrast, blob area / width / height (full-res px).
        # Cued extra points have no blob of their own: they get the smallest blob size.
        m = self.gen.last_map; A = np.zeros((len(sel), 4))
        for r, i in enumerate(sel):
            x, y = int(min(max(pts[i, 0], 0), m.shape[1] - 1)), int(min(max(pts[i, 1], 0), m.shape[0] - 1))
            A[r, 0] = float(m[y, x])
            if st is not None and i < len(st):
                A[r, 1:] = np.asarray(st[i], float) / np.array([self.s ** 2, self.s, self.s])
            else:
                A[r, 1:] = np.array([1.0 / self.s ** 2, 1.0 / self.s, 1.0 / self.s])
        self.last_attrs = A
        out_pts, out_p = pts[sel] / self.s, p[sel]
        if self.score_map is not None:                  # keep decisions above used the raw score; the score handed on
            out_p = np.interp(out_p, *self.score_map)   # to the tracker/classifier is put on the shipped CNN's scale
        self.last_hires = np.zeros(len(sel), bool)
        if self.hires and not self.night:
            out_pts, out_p, cued = self._hires_extra(grey_full, g, out_pts, out_p, cued, rois, sess)
        return out_pts, out_p, cued


def rois_for(tracker, cam, nsig: float = 3.0, min_r: float = 12.0, max_r: float = 300.0):
    """Predicted search ellipses of confirmed tracks in one camera (full-res pixels), for cueing."""
    out = []
    for tr in getattr(tracker, 'tracks', []):
        if not tr.confirmed: continue
        for h in tr.hyps:
            px, z, J = cam.project_jac(h.x[:3])
            if z <= 0: continue
            S = J @ h.P[:3, :3] @ J.T + 4 * np.eye(2)
            rx, ry = max(nsig * np.sqrt(S[0, 0]), min_r), max(nsig * np.sqrt(S[1, 1]), min_r)
            if rx > max_r or ry > max_r: continue
            hover = bool(tr.range_observable and np.linalg.norm(h.x[3:6]) < 1.0)
            out.append((px[0], px[1], rx, ry, hover))
    return out
