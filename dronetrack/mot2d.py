"""Image-plane multi-object tracker for one uncalibrated camera that reports an object from its first detection.

The 3D tracker (tracker.py) is careful by design: a single-camera track is born after many hits and the console
hides the weak ones. For a recorded clip that is scored per frame (MOT files) the opposite is wanted: every
detection starts a track at once, and after the clip finalize() decides which tracks were worth reporting,
fills their gaps and smooths centre and box size. Nothing here needs a calibration.

    trk = Mot2D(Mot2DConfig(fps=30, width=W))
    for dets, shift in frames:           # dets: rows (u, v, score, w, h[, box x, y, w, h]); shift: camera shift or None
        trk.step(dets, shift)
    for tr in trk.finalize(confirmed):   # Track2DOut: id, frames (0-based), xy (centre), wh, score, detected, large
        ...

Camera motion: step() takes the frame-to-frame content shift (CameraDetector.last_shift_vec, in full-res px)
and keeps all tracks in a stabilised frame (image position minus the summed shift), so a hand-held pan does
not look like target motion; the output is mapped back into the image of each frame.

Boxes: a detection is a blob (centre, width, height). On a large aircraft the blob is a fragment, so a row may
also carry the object box from boxes.object_box(). Matching then uses the box centre, and finalize() decides
per track which of the two to report: the object box when it was clearly larger than the blob in most
detections (large_share), else the blob with a minimum size. Mixing them frame by frame would make a 10 px
target jump, and IoU 0.5 on such a box does not forgive that.

What is reported: length and hit ratio remove chance tracks, but persistent clutter (a tree line, dust, a cloud
edge) passes them as easily as a drone does. finalize(confirmed=...) therefore takes the points some other
judge accepted in each frame (Pipeline.objects(): the 3D tracker with its track classifier) and reports only
tracks that such a point fell on; the judge decides what is an object, this tracker supplies the early
frames, the gaps and the box. With the images at hand there is a second, narrower way in for extended objects:
moving_part() (box content that moves against its surroundings, see boxes.track_motion), and merge_comoving()
joins tracks that sit on parts of one aircraft.

Units: pixels and frames. Gates are given at the detector's 480 px working width and scale with the image width.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import savgol_filter


@dataclass
class Mot2DConfig:
    fps: float = 30.0
    width: float = 480.0          # image width in px; the *_px values below are at 480 px and scale with width / 480
    gate_px: float = 4.0          # match radius on the next frame: about 3 sigma of the detector's ~1 px centre noise
    gate_growth_px: float = 1.0   # the radius grows by this per frame without a detection (velocity is uncertain)
    gate_size: float = 0.5        # plus this fraction of the larger of the track's and the detection's box side
    max_gate_px: float = 20.0     # the grown radius stops here, so a long coast cannot sweep up far clutter
    max_coast_s: float = 1.0      # a track waits this long for its next detection
    alpha: float = 0.5            # alpha-beta filter gains (position, velocity per frame)
    beta: float = 0.1
    min_score: float = 0.0        # detections below this never enter
    # finalize(): which tracks are reported
    min_len_s: float = 1.0        # a track must span at least this long from its first to its last detection
    min_hit_ratio: float = 0.25   # and be detected in this share of the frames it spans
    confirm_s: float = 1.0        # with finalize(confirmed=...): an accepted point must lie on it for this long in total
    # finalize(): the reported box
    large_share: float = 0.75     # object boxes are used when this share of the detections had one larger than the blob
    min_box_px: float = 3.0       # smallest box side: a point target still covers about 3 px at the working width
    smooth_s: float = 0.1         # window of the local straight-line fit to the centre: 3 frames at 30 fps. Longer
                                  # windows cost IoU on hand-held clips, the summed shift is noisy by ~0.7 px a frame
    size_smooth_s: float = 1.0    # window of the running median of the box size
    # merge_comoving(): when two tracks are two objects
    min_drift: float = 6.0        # their distance changes along a straight line by this many times its scatter around
                                  # that line (scatter at least the ~1 px detector noise, gate_px / 3)


@dataclass
class _Track:
    id: int
    pos: np.ndarray               # stabilised px
    vel: np.ndarray               # px per frame
    size: float                   # longer side of the last box
    last: int                     # frame of the last detection
    hits: list = field(default_factory=list)    # (frame, score, blob u, v, w, h, box cu, cv, w, h), stabilised


@dataclass
class Track2DOut:
    id: int
    frames: np.ndarray            # consecutive 0-based frame numbers, first to last detection
    xy: np.ndarray                # (n, 2) smoothed box centre in the image of each frame
    wh: np.ndarray                # (n, 2) smoothed box size
    score: float                  # mean detector score over the detections
    detected: np.ndarray          # (n,) bool: False where the frame was filled in
    large: bool                   # True: centre and size come from the object boxes, not the blobs


class Mot2D:
    def __init__(self, cfg: Mot2DConfig | None = None):
        self.cfg = cfg or Mot2DConfig()
        self.k = self.cfg.width / 480.0
        self.f = -1
        self.offset = np.zeros(2)             # summed camera shift up to the current frame
        self.offsets: list[np.ndarray] = []
        self.live: list[_Track] = []
        self.done: list[_Track] = []
        self._next = 1

    def step(self, dets, shift=None) -> list[tuple[int, float, float]]:
        """One frame. dets: rows u, v, score, w, h (blob centre and size; w, h optional), optionally followed by the
        object box x, y, w, h (top left corner). shift: content motion since the last frame in px, or None for a
        still camera. Returns the live tracks as (id, u, v) for a live display."""
        c = self.cfg
        self.f += 1
        if shift is not None:
            self.offset = self.offset + np.asarray(shift, float)
        self.offsets.append(self.offset.copy())
        D = np.asarray(dets, float).reshape(len(dets), -1) if len(dets) else np.zeros((0, 9))
        if D.shape[1] < 5:                                                     # no sizes given: a nominal blob
            D = np.hstack([D[:, :3], np.full((len(D), 2), 6.0 * self.k)])
        if D.shape[1] < 9:                                                     # no object box: the blob is the box
            D = np.hstack([D[:, :5], D[:, :2] - D[:, 3:5] / 2, D[:, 3:5]])
        D = D[D[:, 2] >= c.min_score]
        blob = D[:, :2] - self.offset                                         # into the stabilised frame
        Z = D[:, 5:7] + D[:, 7:9] / 2 - self.offset                           # box centres: what is matched
        side = D[:, 7:9].max(1) if len(D) else np.zeros(0)
        pred = np.array([tr.pos + tr.vel * (self.f - tr.last) for tr in self.live]).reshape(-1, 2)
        used = np.zeros(len(D), bool)
        if len(pred) and len(D):
            dist = np.linalg.norm(pred[:, None] - Z[None], axis=2)
            miss = np.array([self.f - tr.last - 1 for tr in self.live])
            gate = (np.minimum(c.gate_px + c.gate_growth_px * miss, c.max_gate_px) * self.k)[:, None] \
                + c.gate_size * np.maximum(np.array([tr.size for tr in self.live])[:, None], side[None])
            # an established track takes a detection before a newborn does: a small bonus per detection so far
            age = np.array([min(len(tr.hits), 10) for tr in self.live])[:, None]
            cost = np.where(dist <= gate, dist / gate - 0.05 * age, 1e6)
            for r, j in zip(*linear_sum_assignment(cost)):
                if cost[r, j] >= 1e5:
                    continue
                tr = self.live[r]; used[j] = True
                res = Z[j] - pred[r]
                tr.pos = pred[r] + c.alpha * res
                tr.vel = tr.vel + c.beta * res / (self.f - tr.last)
                tr.size = side[j]; tr.last = self.f
                tr.hits.append((self.f, D[j, 2], *blob[j], *D[j, 3:5], *Z[j], *D[j, 7:9]))
        keep = []
        for tr in self.live:                                                  # retire tracks that waited too long
            (keep if self.f - tr.last <= c.max_coast_s * c.fps else self.done).append(tr)
        self.live = keep
        for j in np.flatnonzero(~used):                                       # every unmatched detection is a new track
            self.live.append(_Track(self._next, Z[j].copy(), np.zeros(2), side[j], self.f,
                                    [(self.f, D[j, 2], *blob[j], *D[j, 3:5], *Z[j], *D[j, 7:9])]))
            self._next += 1
        return [(tr.id, *(tr.pos + tr.vel * (self.f - tr.last) + self.offset)) for tr in self.live]

    def finalize(self, confirmed=None) -> list[Track2DOut]:
        """After the last frame: the tracks worth reporting, each from its first to its last detection with gaps
        interpolated, the centre smoothed by a local straight-line fit and the size by a running median.
        confirmed: per frame, the image points (n, 2) that another judge accepted as objects; if given, a track is
        reported only when such a point lies on its box (grown by the match radius) for confirm_s in total."""
        c = self.cfg
        off = np.array(self.offsets).reshape(-1, 2)
        out = []
        for tr in sorted(self.done + self.live, key=lambda t: t.id):
            h = np.array(tr.hits)
            f0, f1 = int(h[0, 0]), int(h[-1, 0])
            span = f1 - f0 + 1
            if span < c.min_len_s * c.fps or len(h) / span < c.min_hit_ratio:
                continue
            fr = np.arange(f0, f1 + 1)
            grown = h[:, 8] * h[:, 9] > 1.5 * h[:, 4] * h[:, 5]               # object_box found more than the blob
            large = bool(grown.mean() >= c.large_share)
            g = h[grown][:, [0, 6, 7, 8, 9]] if large else h[:, [0, 2, 3, 4, 5]]   # frame, centre, size to report
            xy = np.stack([np.interp(fr, g[:, 0], g[:, 1]), np.interp(fr, g[:, 0], g[:, 2])], 1)
            wh = np.stack([np.interp(fr, g[:, 0], g[:, 3]), np.interp(fr, g[:, 0], g[:, 4])], 1)
            xy = smooth_line(xy, c.smooth_s * c.fps) + off[fr]
            wh = np.maximum(running_median(wh, c.size_smooth_s * c.fps), c.min_box_px * self.k)
            if confirmed is not None:
                r = wh / 2 + c.gate_px * self.k
                n = sum(1 for k_, f in enumerate(fr) if f < len(confirmed) and len(confirmed[f]) and
                        (np.abs(np.asarray(confirmed[f], float).reshape(-1, 2) - xy[k_]) <= r[k_]).all(1).any())
                if n < c.confirm_s * c.fps:
                    continue
            out.append(Track2DOut(tr.id, fr, xy, wh, float(h[:, 1].mean()), np.isin(fr, h[:, 0].astype(int)), large))
        return out


    def moving_part(self, tr: Track2DOut, motion: np.ndarray) -> Track2DOut | None:
        """The part of a track on which the images show an extended object flying on its own, or None. motion: its
        rows (measurable, moving, sky) from boxes.track_motion().
        Only a box large enough to show texture of its own in most frames can pass: that texture must move against
        the texture around the box in confirm_s worth of frames. A box on trees or a cloud holds scenery that
        moves with its surroundings, however the box itself wanders. And in most of those frames the box must be
        above the skyline: below it, one moving camera cannot tell a mover from something at another depth
        (parallax; a gun barrel or a roof rack in front of the lens slides over the far scene like an aircraft),
        the same reason alarm._below_skyline keeps such tracks quiet. The track is cut to the stretch in which
        the content moves in most frames of a confirm_s window: before and after, the box was on scenery (smoke
        behind the aircraft, a cloud it flew in front of).
        A point target has no texture to check and its path is no proof either (parallax again), so it returns
        None and is left to finalize(confirmed=...)."""
        c = self.cfg
        meas, mov, sky = motion[:, 0].astype(float), motion[:, 1].astype(float), motion[:, 2].astype(float)
        w = max(int(c.confirm_s * c.fps), 1)
        if meas.mean() < 0.5 or mov.sum() < w or (mov * sky).sum() < 0.5 * mov.sum():
            return None
        share = np.convolve(mov, np.ones(w), 'same') / np.convolve(np.ones(len(mov)), np.ones(w), 'same')
        on = np.flatnonzero((share >= 0.5) & tr.detected)                     # from a detection to a detection
        if len(on) < 2:
            return None
        i = slice(on[0], on[-1] + 1)
        return Track2DOut(tr.id, tr.frames[i], tr.xy[i], tr.wh[i], tr.score, tr.detected[i], tr.large)

    def merge_comoving(self, tracks: list[Track2DOut]) -> list[Track2DOut]:
        """Tracks on the parts of one aircraft -> one track with the union box. Two tracks are taken for one object
        when, while both exist, their boxes touch (within the match radius) in at least half of the frames and
        their centres do not drift apart: a steady change of their distance (min_drift) by more than the larger
        box plus the match radius. Parts of a rigid body keep their distance, two aircraft or an aircraft and
        clutter do not. The merged track keeps the
        lowest id, spans all members and its box size is smoothed again (parts come and go)."""
        c = self.cfg
        gate = c.gate_px * self.k
        n = len(tracks)
        group = list(range(n))
        for i in range(n):
            for j in range(i + 1, n):
                a, b = tracks[i], tracks[j]
                f0, f1 = max(a.frames[0], b.frames[0]), min(a.frames[-1], b.frames[-1])
                if f1 - f0 < 2:
                    continue
                ia, ib = slice(f0 - a.frames[0], f1 - a.frames[0] + 1), slice(f0 - b.frames[0], f1 - b.frames[0] + 1)
                d = a.xy[ia] - b.xy[ib]
                touch = (np.abs(d) <= (a.wh[ia] + b.wh[ib]) / 2 + gate).all(1)
                disp, ratio = drift(np.arange(f0, f1 + 1.0), d, gate / 3)
                apart = ratio >= c.min_drift and disp >= max(np.median(a.wh[ia].max(1)), np.median(b.wh[ib].max(1))) + gate
                if touch.mean() >= 0.5 and not apart:
                    gi, gj = group[i], group[j]
                    group = [gi if g == gj else g for g in group]
        out = []
        for g in sorted(set(group)):
            m = [tracks[i] for i in range(n) if group[i] == g]
            if len(m) == 1:
                out.append(m[0]); continue
            fr = np.arange(min(t.frames[0] for t in m), max(t.frames[-1] for t in m) + 1)
            lo, hi = np.full((len(fr), 2), np.inf), np.full((len(fr), 2), -np.inf)
            det = np.zeros(len(fr), bool)
            for t in m:
                i = slice(t.frames[0] - fr[0], t.frames[-1] - fr[0] + 1)
                lo[i], hi[i] = np.minimum(lo[i], t.xy - t.wh / 2), np.maximum(hi[i], t.xy + t.wh / 2)
                det[i] |= t.detected
            ok = np.isfinite(lo[:, 0])                                       # members need not overlap all the way
            lo, hi = (np.stack([np.interp(fr, fr[ok], v[ok, 0]), np.interp(fr, fr[ok], v[ok, 1])], 1) for v in (lo, hi))
            wh = running_median(hi - lo, c.size_smooth_s * c.fps)
            w = np.array([t.detected.sum() for t in m], float)
            out.append(Track2DOut(min(t.id for t in m), fr, (lo + hi) / 2, wh, float(np.dot([t.score for t in m], w) / w.sum()),
                                  det, any(t.large for t in m)))
        return out


def drift(t: np.ndarray, p: np.ndarray, noise: float) -> tuple[float, float]:
    """Least-squares straight line through positions p (n, 2) at times t: the displacement along it from the first
    to the last sample, and that displacement over the rms distance of the samples from the line (at least noise)."""
    if len(t) < 3:
        return 0.0, 0.0
    A = np.stack([t - t.mean(), np.ones(len(t))], 1)
    co = np.linalg.lstsq(A, p, rcond=None)[0]
    disp = float(np.linalg.norm(co[0]) * (t[-1] - t[0]))
    return disp, disp / max(float(np.sqrt(((p - A @ co) ** 2).sum(1).mean())), noise)


def smooth_line(x: np.ndarray, window: float) -> np.ndarray:
    """Local straight-line fit over `window` samples along axis 0 (a moving average that does not lag at the ends)."""
    w = min(int(window) // 2 * 2 + 1, (len(x) - 1) // 2 * 2 + 1)
    return savgol_filter(x, w, 1, axis=0, mode='interp') if w >= 3 else x


def running_median(x: np.ndarray, window: float) -> np.ndarray:
    """Running median over `window` samples along axis 0, the window shrinking at the ends."""
    r = max(int(window) // 2, 0)
    return np.array([np.median(x[max(i - r, 0):i + r + 1], axis=0) for i in range(len(x))])


def merge_contained(rows) -> np.ndarray:
    """Rows u, v, score, w, h, box x, y, w, h: drop every row whose blob centre lies inside a larger row's object
    box, so several detections on the parts of one large aircraft become one measurement. The survivor takes the
    best score of its group."""
    R = np.array(rows, float).reshape(-1, 9)
    keep: list[int] = []
    for i in np.argsort(-R[:, 7] * R[:, 8], kind='stable'):
        for j in keep:
            if R[j, 5] <= R[i, 0] <= R[j, 5] + R[j, 7] and R[j, 6] <= R[i, 1] <= R[j, 6] + R[j, 8]:
                R[j, 2] = max(R[j, 2], R[i, 2])
                break
        else:
            keep.append(i)
    return R[sorted(keep)]
