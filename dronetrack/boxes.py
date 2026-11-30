"""Object box around a track point, for reporting (MOT export, overlays). Not used by detection or alarms.

The detector's blob is the strongest motion x contrast spot, which on a large aircraft (a 200 px helicopter) is a
small fragment of it. object_box() looks at a window around the point at a coarse scale, separates foreground from
a smooth background estimate, and returns the connected foreground region that contains (or touches) the point.
When that region is not clearly larger than the blob, the blob box is kept, so small targets are unchanged.

track_motion() checks, for finished image-plane tracks, whether the texture inside each box moves differently from
the texture around it from frame to frame, and whether the box is in the sky (Mot2D.moving_part() decides with that).
"""
from __future__ import annotations
import cv2
import numpy as np


def _region(grey, u, v, half, bw, bh, max_side):
    """Foreground component at (u, v) inside a window of half-size `half`; returns (box, touches_border) or None."""
    H, W = grey.shape[:2]
    x0, y0, x1, y1 = max(int(u) - half, 0), max(int(v) - half, 0), min(int(u) + half, W), min(int(v) + half, H)
    win = grey[y0:y1, x0:x1]
    if win.size == 0 or min(win.shape) < 8:
        return None
    k = min(max_side / max(win.shape), 1.0)
    small = cv2.resize(win, None, fx=k, fy=k, interpolation=cv2.INTER_AREA).astype(np.float32) if k < 1 else win.astype(np.float32)
    bg = cv2.GaussianBlur(small, (0, 0), max(small.shape) / 6.0)
    d = np.abs(small - bg)
    mad = float(np.median(np.abs(d - np.median(d)))) + 1e-3
    mask = (d > max(4.0 * mad + float(np.median(d)), 10.0)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=2)
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None
    cu, cv_ = (u - x0) * k, (v - y0) * k
    r = max(2.0, 0.5 * max(bw, bh) * k + 2)
    best = None
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if x - r <= cu <= x + w + r and y - r <= cv_ <= y + h + r and (best is None or a > st[best][4]):
            best = i
    if best is None:
        return None
    x, y, w, h, _ = st[best]
    if w >= mask.shape[1] - 1 and h >= mask.shape[0] - 1:          # the whole window: background, not an object
        return None
    touches = x <= 0 or y <= 0 or x + w >= mask.shape[1] - 1 or y + h >= mask.shape[0] - 1
    return (x0 + x / k, y0 + y / k, w / k, h / k), touches


def object_box(grey: np.ndarray, u: float, v: float, blob_wh=None, max_side: int = 128):
    """(x, y, w, h) in full-resolution pixels. grey: the current full-resolution grey frame; (u, v) the track
    point; blob_wh: the detector's blob width/height (full-res px), used as the fallback and as a lower bound.
    The window starts at about 4x the blob and doubles while the region found touches its edge (a large aircraft
    does not fit), up to 0.35 of the shorter image side."""
    H, W = grey.shape[:2]
    bw, bh = (blob_wh if blob_wh is not None else (6.0, 6.0))
    fallback = (u - bw / 2, v - bh / 2, bw, bh)
    cap = int(0.35 * min(W, H))
    half = int(min(max(4 * max(bw, bh), 48), cap))
    out = None
    while True:
        r = _region(grey, u, v, half, bw, bh, max_side)
        if r is None:
            break
        out, touches = r
        if not touches or half >= cap:
            break
        half = min(half * 2, cap)
    if out is None or out[2] * out[3] < 2.0 * bw * bh:            # not clearly larger than the blob: keep the blob
        return fallback
    return tuple(float(v_) for v_ in out)


def box_motion(prev: np.ndarray, cur: np.ndarray, xy, wh, margin: float, win: int = 15, max_side: int = 256):
    """Does the content of one box move against its surroundings between two grey frames? Corners are tracked (LK,
    checked forwards and backwards) in a window of the box plus `margin` on every side. Returns (measurable, moving):
    measurable: the box is at least one LK window wide and high and there are corners both inside it and around
    it (in clear sky there is nothing around it to compare with: not measurable);
    moving: most of the corners inside move against the median flow of those around the box by more than their
    own spread (parallax, wind in vegetation), at least half a pixel."""
    H, W = prev.shape[:2]
    xy, wh = np.asarray(xy, float), np.asarray(wh, float)
    x0, y0 = int(max(xy[0] - wh[0] / 2 - margin, 0)), int(max(xy[1] - wh[1] / 2 - margin, 0))
    x1, y1 = int(min(xy[0] + wh[0] / 2 + margin, W)), int(min(xy[1] + wh[1] / 2 + margin, H))
    if min(wh) < win or x1 - x0 < win or y1 - y0 < win:
        return False, False
    a, b = prev[y0:y1, x0:x1], cur[y0:y1, x0:x1]
    s = min(max_side / max(a.shape), 1.0)                          # a large aircraft: coarser, the flow is scaled back
    if s < 1:
        a, b = (cv2.resize(i, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) for i in (a, b))
    p = cv2.goodFeaturesToTrack(a, 300, 0.02, 3, blockSize=5)
    if p is None:
        return False, False
    lk = dict(winSize=(win, win), maxLevel=2)
    q, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, **lk)
    p2, st2, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **lk)
    ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.abs(p - p2).reshape(-1, 2).max(1) < 0.5)
    P, fl = p.reshape(-1, 2)[ok] / s + (x0, y0), (q - p).reshape(-1, 2)[ok] / s
    inside = (np.abs(P - xy) <= wh / 2).all(1)
    ring = (np.abs(P - xy) > wh / 2 + win / 2).any(1)              # half a window away, so the box content is not in it
    if inside.sum() < 3 or ring.sum() < 4:
        return False, False
    bg = np.median(fl[ring], 0)
    spread = float(np.median(np.linalg.norm(fl[ring] - bg, axis=1)))
    away = np.linalg.norm(fl[inside] - bg, axis=1) > max(0.5, 3.0 * spread)
    return True, bool(away.sum() >= 0.5 * inside.sum())


def track_motion(greys, tracks, margin_px: float = 16.0) -> dict:
    """One pass over the grey frames of a clip (any iterable, frame 0 first) for the tracks of Mot2D.finalize().
    Returns id -> bool array (len(track), 3): measurable, moving from this frame to the next (see box_motion) and
    sky: the box centre lies above the skyline of this frame (views.skyline at 480 px width; the last row repeats
    the one before). The window margin is the larger box side, at least margin_px (pass it at the image scale:
    16 px at 480 px width)."""
    from .views import skyline
    out = {t.id: np.zeros((len(t.frames), 3), bool) for t in tracks}
    prev = None
    for f, g in enumerate(greys):
        if prev is not None:
            now = [(t, f - 1 - int(t.frames[0])) for t in tracks if 0 <= f - 1 - int(t.frames[0]) < len(t.frames) - 1]
            if now:
                k = 480.0 / prev.shape[1]
                sk = skyline(cv2.resize(prev, None, fx=k, fy=k, interpolation=cv2.INTER_AREA))
            for t, i in now:
                x = int(np.clip(t.xy[i][0] * k, 0, len(sk) - 1))
                out[t.id][i] = (*box_motion(prev, g, t.xy[i], t.wh[i], max(float(max(t.wh[i])), margin_px)), t.xy[i][1] * k <= sk[x])
        prev = g
    for a in out.values():
        if len(a) > 1:
            a[-1] = a[-2]
    return out
