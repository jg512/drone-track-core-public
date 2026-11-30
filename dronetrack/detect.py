"""Cheap small-target detectors (all CPU / Raspberry-Pi friendly).

Every detector works on grey frames at a processing scale and returns candidates
as an (N,3) array [x, y, score] in processing-scale pixel coordinates.

  diff   : multi-frame differencing  min(|I_t - I_{t-2}|, |I_t - I_{t-4}|)  + adaptive threshold
  mog2   : OpenCV MOG2 background subtraction + blobs
  lcm    : local-contrast map  max(top-hat, black-hat) (point-target filter used in IR small-target
           detection / star trackers) + adaptive threshold
  fused  : sqrt(diff * lcm) -> moving AND point-like  (candidate generator for the CNN stage)
"""
from __future__ import annotations
import numpy as np
import cv2


SUBPIXEL = True
LAST = {'ncomp': 0}          # diagnostics: number of connected components in the last _blobs call


def _blobs(score_map, thr, max_n=50, min_area=1, stats_out=None, grid=0, merge=False, big_area=0, big_n=5, snr_rank=False):
    """grid > 0: spatial quota - at most ceil(2*max_n/grid^2) components per grid cell are taken first, so one busy
    region (a crowd, a road, a tree) cannot use up all max_n slots; leftover slots go to the next strongest.
    merge: 3x3 dilation before labelling, so fragments of one extended object become one component.
    big_area > 0: point targets and extended movers get separate budgets. Components larger than big_area px
    (people, cars, branches close to the camera) compete only for big_n slots; small ones for max_n. A far drone
    is a point target and is no longer outranked by the strong but extended response of a nearby person."""
    m = (score_map > thr).astype(np.uint8)
    if merge:
        m = cv2.dilate(m, np.ones((3, 3), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m, connectivity=8)
    LAST['ncomp'] = n - 1
    if n <= 1:
        arr = np.zeros((0, 6))
    else:
        # per-component peak value, vectorised; only the strongest max_n components are localised
        idx = lab.ravel(); fg = idx > 0
        peak = np.zeros(n, np.float64)
        np.maximum.at(peak, idx[fg], score_map.ravel()[fg])
        peak[0] = -np.inf
        peak[stats[:, cv2.CC_STAT_AREA] < min_area] = -np.inf
        rank = peak
        if snr_rank and np.ndim(thr) == 2:
            # rank by local signal-to-clutter ratio (peak / local CFAR threshold), not raw peak: a faint target in a
            # quiet patch of sky beats a strong response inside a busy, high-threshold region
            tpk = np.zeros(n, np.float64); np.maximum.at(tpk, idx[fg], (score_map / np.maximum(thr, 1e-3)).ravel()[fg])
            tpk[0] = -np.inf; tpk[~np.isfinite(peak)] = -np.inf; rank = tpk
        order = np.argsort(-rank)
        if big_area:
            area = stats[:, cv2.CC_STAT_AREA]; big = area > big_area
            ob = [i for i in order if big[i] and np.isfinite(peak[i])][:big_n]
            order = np.array([i for i in order if not big[i]], int)
        else:
            ob = []
        if grid and len(order) > max_n:
            Hm, Wm = score_map.shape; cap = int(np.ceil(2 * max_n / grid ** 2))
            cx = np.minimum((cent[:, 0] * grid / Wm).astype(int), grid - 1); cy = np.minimum((cent[:, 1] * grid / Hm).astype(int), grid - 1)
            cell = cy * grid + cx; used = np.zeros(grid * grid, int); first, rest = [], []
            for i in order:
                if not np.isfinite(peak[i]): break
                if used[cell[i]] < cap and len(first) < max_n: first.append(i); used[cell[i]] += 1
                else: rest.append(i)
            order = np.array((first + rest)[:max_n], int)
        else:
            order = order[:max_n]
        if len(ob):
            order = np.r_[order, np.array(ob, int)]
        out = []
        for i in order:
            if not np.isfinite(peak[i]):
                break
            x, y, w, h = stats[i, :4]
            patch = np.where(lab[y:y + h, x:x + w] == i, score_map[y:y + h, x:x + w], -np.inf)
            k = int(np.argmax(patch)); py, px = divmod(k, w)
            gx, gy = x + px, y + py
            if SUBPIXEL:                                   # 3x3 parabolic peak refinement (sub-pixel position)
                H_, W_ = score_map.shape
                if 0 < gx < W_ - 1:
                    l_, c_, r_ = score_map[gy, gx - 1], score_map[gy, gx], score_map[gy, gx + 1]
                    den = l_ - 2 * c_ + r_
                    if den < 0: gx = gx + float(np.clip(0.5 * (l_ - r_) / den, -0.5, 0.5))
                if 0 < gy < H_ - 1:
                    u_, c_, d_ = score_map[gy - 1, x + px], score_map[gy, x + px], score_map[gy + 1, x + px]
                    den = u_ - 2 * c_ + d_
                    if den < 0: gy = gy + float(np.clip(0.5 * (u_ - d_) / den, -0.5, 0.5))
            out.append((gx, gy, float(peak[i]), float(stats[i, cv2.CC_STAT_AREA]), float(w), float(h)))
        arr = np.array(out, float).reshape(-1, 6)
    if stats_out is not None:
        stats_out.append(arr[:, 3:])
    return arr[:, :3]


def _cfar(img, k, block=32):
    """Adaptive threshold map: local mean + k * local std (blockwise, cheap)."""
    small = cv2.resize(img, (max(img.shape[1] // block, 1), max(img.shape[0] // block, 1)), interpolation=cv2.INTER_AREA)
    sq = cv2.resize(img * img, small.shape[::-1], interpolation=cv2.INTER_AREA)
    std = np.sqrt(np.maximum(sq - small * small, 1e-6))
    thr = small + k * std
    return cv2.resize(thr, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)


class Stabilizer:
    """Global-translation stabiliser: phase correlation between consecutive frames on a 1/4-size copy
    (sub-ms). Keeps a frame history and returns it re-aligned to the newest frame."""

    def __init__(self, n=5, scale=0.25, min_shift=0.3):
        self.n, self.s, self.min_shift = n, scale, min_shift
        self.frames, self.off = [], []          # off[i] = cumulative (dx,dy) of frame i in a common frame
        self.prev_small = None
        self.win = None

    def _lk_shift(self, small_u8):
        """Global image motion as the median of sparse Lucas-Kanade flows (robust to moving objects and to
        burned-in overlays, which are a minority of the tracked corners). Sub-pixel and unbiased, unlike
        phase correlation on a small image."""
        prev = self.prev_u8; self.prev_u8 = small_u8
        if prev is None or prev.shape != small_u8.shape:
            return np.zeros(2), 0.0
        p = cv2.goodFeaturesToTrack(prev, 150, 0.01, 6)
        if p is None or len(p) < 8:
            return np.zeros(2), 0.0
        q, st, _ = cv2.calcOpticalFlowPyrLK(prev, small_u8, p, None, winSize=(15, 15), maxLevel=3)
        d = (q - p)[st[:, 0] == 1].reshape(-1, 2)
        if len(d) < 8:
            return np.zeros(2), 0.0
        med = np.median(d, 0); inl = float(np.mean(np.linalg.norm(d - med, axis=1) < 0.5))
        return med / self.s, inl

    def push(self, g):
        if getattr(self, 'method', 'phase') == 'lk':
            small = cv2.resize(g, None, fx=self.s, fy=self.s, interpolation=cv2.INTER_AREA)
            small = small if small.dtype == np.uint8 else np.clip(small, 0, 255).astype(np.uint8)
            if not hasattr(self, 'prev_u8'): self.prev_u8 = None
            d, inl = self._lk_shift(small)
            if inl < 0.3 or np.hypot(*d) < getattr(self, 'deadband', 0.0):
                d = np.zeros(2) if inl < 0.3 else (np.zeros(2) if np.hypot(*d) < getattr(self, 'deadband', 0.0) else d)
            self.last_shift = d
            base = self.off[-1] if self.off else np.zeros(2)
            self.frames.append(g); self.off.append(base + d)
            if len(self.frames) > self.n:
                self.frames.pop(0); self.off.pop(0)
            return
        small = cv2.resize(g, None, fx=self.s, fy=self.s, interpolation=cv2.INTER_AREA).astype(np.float32)
        if self.win is None or self.win.shape[::-1] != small.shape[:2][::-1]:
            self.win = cv2.createHanningWindow(small.shape[::-1], cv2.CV_32F)
        d = np.zeros(2)
        if self.prev_small is not None:
            (dx, dy), resp = cv2.phaseCorrelate(self.prev_small, small, self.win)
            if resp > getattr(self, 'min_resp', 0.05):
                d = np.array([dx, dy]) / self.s
                if np.hypot(*d) < getattr(self, 'deadband', 0.0):
                    d = np.zeros(2)          # static camera: sub-pixel 'shifts' come from moving objects, not the camera
        self.prev_small = small
        base = self.off[-1] if self.off else np.zeros(2)
        self.frames.append(g); self.off.append(base + d)
        if len(self.frames) > self.n:
            self.frames.pop(0); self.off.pop(0)

    def aligned(self, k):
        """k-th history frame (negative index) warped into the newest frame's coordinates."""
        f = self.frames[k]
        sh = self.off[-1] - self.off[k]
        if np.hypot(*sh) < self.min_shift:
            return f
        M = np.float32([[1, 0, sh[0]], [0, 1, sh[1]]])
        return cv2.warpAffine(f, M, (f.shape[1], f.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class DiffDetector:
    name = 'diff'

    def __init__(self, k=6.0, steps=(2, 4), stabilize=False):
        self.k, self.steps = k, steps
        self.hist = []
        self.last_map = None
        self.stab = Stabilizer(n=max(steps) + 1) if stabilize else None

    def __call__(self, g):
        g = g.astype(np.float32)
        if self.stab is not None:
            self.stab.push(g)
            if len(self.stab.frames) <= max(self.steps):
                self.last_map = np.zeros_like(g)
                return np.zeros((0, 3))
            self.hist = [self.stab.aligned(-1 - i) for i in range(max(self.steps), -1, -1)]
        else:
            self.hist.append(g)
        if len(self.hist) > max(self.steps) + 1:
            self.hist.pop(0)
        if len(self.hist) <= max(self.steps):
            self.last_map = np.zeros_like(g)
            return np.zeros((0, 3))
        d = None
        for s in self.steps:
            di = cv2.absdiff(g, self.hist[-1 - s])
            d = di if d is None else np.minimum(d, di)
        d = cv2.GaussianBlur(d, (3, 3), 0)
        self.last_map = d
        if getattr(self, 'map_only', False):
            return None
        thr = np.maximum(_cfar(d, self.k), 6.0)
        return _blobs(d, thr)


class MOG2Detector:
    name = 'mog2'

    def __init__(self, var=16):
        self.bs = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=var, detectShadows=False)
        self.ker = np.ones((2, 2), np.uint8)

    def __call__(self, g):
        fg = self.bs.apply(g)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.ker)
        return _blobs(fg.astype(np.float32), 127)


class LCMDetector:
    name = 'lcm'

    def __init__(self, k=7.0, ksize=7):
        self.k = k
        self.ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        self.last_map = None

    def __call__(self, g):
        g = g.astype(np.float32)
        th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, self.ker)
        bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, self.ker)
        m = np.maximum(th, bh)
        self.last_map = m
        if getattr(self, 'map_only', False):
            return None
        thr = np.maximum(_cfar(m, self.k), 8.0)
        return _blobs(m, thr)


class FusedDetector:
    """Moving AND point-like: geometric mean of difference map and local-contrast map."""
    name = 'fused'

    def __init__(self, k=5.0, ksize=7, max_n=30, stabilize=False):
        self.diff = DiffDetector(stabilize=stabilize)
        self.lcm = LCMDetector(ksize=ksize)
        self.diff.map_only = True; self.lcm.map_only = True   # only the maps are needed here
        self.k, self.max_n = k, max_n
        self.last_map = None

    def __call__(self, g):
        self.diff(g)
        ov = getattr(self, 'override', None)           # (difference map, contrast map) from a high-resolution front end
        if ov is None:
            self.lcm(g)
            d, l = self.diff.last_map, self.lcm.last_map
        else:
            self.override = None
            d = ov[0] if ov[0] is not None else self.diff.last_map
            l = self.lcm.last_map = ov[1]
            if self.diff.last_map is None or not self.diff.last_map.any():
                d = self.diff.last_map
        if d is None or not d.any():
            self.last_map = np.zeros(g.shape, np.float32)
            return np.zeros((0, 3))
        if getattr(self, 'motion_tophat', False):
            # point-like MOTION: keep only motion blobs smaller than the kernel. A car or a walking person moves over
            # an area much larger than a far drone; a drone's motion footprint is compact.
            d = cv2.morphologyEx(d, cv2.MORPH_TOPHAT, self.lcm.ker)
        m = np.sqrt(d * l)
        if getattr(self, 'osd_mask', False) and self.diff.stab is not None:
            m = m * self._osd(g)
        if getattr(self, 'var_norm', False):
            m = self._var_norm(m)
        self.last_map = m
        thr = np.maximum(_cfar(m, self.k), 3.0)
        st = []
        out = _blobs(m, thr, max_n=self.max_n, stats_out=st, grid=getattr(self, 'grid', 0), merge=getattr(self, 'merge', False),
                     big_area=getattr(self, 'big_area', 0), big_n=getattr(self, 'big_n', 5), snr_rank=getattr(self, 'snr_rank', False))
        self.last_stats = st[0]          # (N,3): blob area, width, height (processing-scale px)
        return out


def _fused_var_norm(self, m):
    """Per-pixel temporal statistics of the score map (vegetation, water, flicker are spatially stationary and
    temporally persistent; a transiting drone is neither). EMA mean/second moment at 1/4 resolution, time
    constant ~var_tau frames; the map is divided by (1 + sigma_pix / sigma_ref) so busy pixels need a stronger
    response, quiet pixels are unchanged."""
    H, W = m.shape; sm = cv2.resize(m, (max(W // 4, 1), max(H // 4, 1)), interpolation=cv2.INTER_AREA)
    sm = cv2.dilate(sm, np.ones((3, 3), np.uint8))           # flickering leaves move around by a few pixels
    st = getattr(self, '_vs', None)
    if st is None or st[0].shape != sm.shape:
        st = self._vs = [sm.copy(), sm * sm, 0]
    st[2] += 1; a = max(1.0 / st[2], 1.0 / getattr(self, 'var_tau', 450.0))
    st[0] += a * (sm - st[0]); st[1] += a * (sm * sm - st[1])
    sig = np.sqrt(np.maximum(st[1] - st[0] ** 2, 0)) + st[0]   # spread + mean level of the response
    ref = max(float(np.median(sig)), 0.5)
    g = 1.0 / (1.0 + cv2.resize(sig, (W, H), interpolation=cv2.INTER_LINEAR) / (getattr(self, 'var_mult', 4.0) * ref))
    return m * g


FusedDetector._var_norm = _fused_var_norm


def _fused_osd(self, g):
    """Burned-in overlays (text, crosshair, logos) on a moving camera: sharp pixels that do not change in the
    RAW image while the camera moves. Physically impossible for scene content, so they are masked. Returns a
    multiplicative mask (1 = keep)."""
    stab = self.diff.stab; H, W = g.shape
    sm = cv2.resize(g, (max(W // 2, 1), max(H // 2, 1)), interpolation=cv2.INTER_AREA).astype(np.float32)
    st = getattr(self, '_osd_st', None)
    if st is None or st['prev'].shape != sm.shape:
        st = self._osd_st = dict(prev=sm, still=np.zeros_like(sm), moving=0.0, mask=np.ones((H, W), np.float32))
        return st['mask']
    sh = float(np.hypot(*getattr(stab, 'last_shift', np.zeros(2))))
    if sh > 0.75:                                    # camera is moving this frame
        st['moving'] += 1
        grad = cv2.morphologyEx(sm, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        still = (np.abs(sm - st['prev']) < 1.5) & (grad > 25)
        st['still'] = 0.9 * st['still'] + 0.1 * still
        if st['moving'] >= 5:
            osd = cv2.dilate((st['still'] > 0.6).astype(np.uint8), np.ones((5, 5), np.uint8))
            st['mask'] = 1.0 - cv2.resize(osd.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)
    st['prev'] = sm
    return st['mask']


FusedDetector._osd = _fused_osd

DETECTORS = {'diff': DiffDetector, 'mog2': MOG2Detector, 'lcm': LCMDetector, 'fused': FusedDetector}
