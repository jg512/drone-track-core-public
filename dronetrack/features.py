"""Per-track features for the drone / not-drone classifier, and a simple 2D linker for single-camera use.

A "track" here is the per-camera history of one object: positions (xy), CNN scores (p), detector map
contrast (c), blob statistics (a = area, width, height) and frame indices (f). 22 features describe how the
object moves (speed in body lengths, turning, straightness, acceleration), how it looks over time (score
level and spread, size, aspect ratio) and how its brightness and area flicker (rotors and wing beats
modulate both, in different frequency bands).
"""
import numpy as np

FPS = 30.0


def tracks_with_attrs(dets, gate=25.0, min_len=30):
    active, done = [], []
    for f, D in enumerate(dets):
        used = set(); nxt = []
        for tr in active:
            if len(D):
                pred = tr['xy'][-1] + (tr['xy'][-1] - tr['xy'][-2] if len(tr['xy']) > 1 else 0)
                d = np.hypot(D[:, 0] - pred[0], D[:, 1] - pred[1]); d[list(used)] = 1e9
                j = int(np.argmin(d))
                if d[j] < gate:
                    tr['xy'].append(D[j, :2]); tr['p'].append(D[j, 2]); tr['c'].append(D[j, 3]); tr['f'].append(f)
                    tr['a'].append(D[j, 4:7] if D.shape[1] >= 7 else np.ones(3))
                    tr['miss'] = 0; used.add(j); nxt.append(tr); continue
            tr['miss'] += 1
            (nxt if tr['miss'] <= 5 else done).append(tr)
        for j in range(len(D)):
            if j not in used:
                nxt.append(dict(xy=[D[j, :2]], p=[D[j, 2]], c=[D[j, 3]], f=[f], a=[D[j, 4:7] if D.shape[1] >= 7 else np.ones(3)], miss=0))
        active = nxt
    done += active
    return [t for t in done if len(t['f']) >= min_len]


def features(tr):
    xy = np.array(tr['xy'], float); f = np.array(tr['f']); p = np.array(tr['p']); c = np.array(tr['c'], float)
    dt = np.maximum(np.diff(f), 1) / FPS
    v = np.diff(xy, axis=0) / dt[:, None]
    sp = np.linalg.norm(v, axis=1)
    acc = np.linalg.norm(np.diff(v, axis=0), axis=1) / dt[1:] if len(v) > 1 else np.zeros(1)
    ang = np.arctan2(v[:, 1], v[:, 0]); dang = np.abs(np.angle(np.exp(1j * np.diff(ang)))) if len(ang) > 1 else np.zeros(1)
    path = sp.sum() * dt.mean() + 1e-6
    straight = np.linalg.norm(xy[-1] - xy[0]) / path
    # brightness/contrast flicker spectrum (wingbeat / rotor)
    cs = c - np.convolve(c, np.ones(9) / 9, 'same')
    F = np.abs(np.fft.rfft(cs * np.hanning(len(cs)))) ** 2
    fr = np.fft.rfftfreq(len(cs), 1 / FPS)
    band = F[(fr >= 2) & (fr <= 12)].sum() / (F[fr > 0.5].sum() + 1e-9)
    peak = fr[1:][np.argmax(F[1:])] if len(F) > 1 else 0
    A = np.array(tr['a'], float); area = np.maximum(A[:, 0], 1.0); size = np.sqrt(area)
    asp = np.maximum(A[:, 1], 1) / np.maximum(A[:, 2], 1)
    bl = np.median(sp) / (np.median(size) + 1e-6)                       # speed in body-lengths / s
    ar = area - np.convolve(area, np.ones(9) / 9, 'same')
    Fa = np.abs(np.fft.rfft(ar * np.hanning(len(ar)))) ** 2
    aband = Fa[(fr >= 2) & (fr <= 12)].sum() / (Fa[fr > 0.5].sum() + 1e-9)
    shape = [bl, np.percentile(acc, 90) / (np.median(size) + 1e-6), area.std() / area.mean(), aband,
             np.std(np.log(asp)), np.median(size)]
    return np.array(shape + [p.mean(), np.median(p), p.std(), np.percentile(p, 90), (p > 0.5).mean(),
                     np.median(sp), sp.std() / (np.median(sp) + 1), np.percentile(acc, 90) / (np.median(sp) + 1),
                     dang.mean(), np.percentile(dang, 90), straight,
                     c.mean(), c.std() / (c.mean() + 1e-6), band, peak, len(f) / FPS])


FEATS = ['bodylen_speed', 'acc90_bodylen', 'area_cv', 'area_flicker', 'aspect_logstd', 'size_med_px', 'p_mean', 'p_med', 'p_std', 'p_90', 'p_frac50', 'speed_med', 'speed_cv', 'acc90_rel', 'turn_mean', 'turn_90',
         'straight', 'contrast_mean', 'contrast_cv', 'flicker_band', 'flicker_peak_hz', 'duration']


# ---- v3 features: motion measured over a 0.4 s baseline (frame-to-frame differences of tiny, far targets are
# dominated by ~1 px of position noise), path wiggle, and the same measures over a 3 s context window.
LAG, CTX_FRAMES = 12, 90


def motion_lag(xy, f, size):
    xy = np.asarray(xy, float); f = np.asarray(f, float); n = len(xy)
    if n <= LAG + 2: return np.zeros(7)
    d = (xy[LAG:] - xy[:-LAG]) / np.maximum(f[LAG:] - f[:-LAG], 1)[:, None] * FPS
    sp = np.linalg.norm(d, axis=1); med = np.median(sp) + 1e-6
    ang = np.arctan2(d[:, 1], d[:, 0]); k = LAG
    dang = np.abs(np.angle(np.exp(1j * (ang[k:] - ang[:-k])))) if len(ang) > k else np.zeros(1)
    acc = np.linalg.norm(d[k:] - d[:-k], axis=1) if len(d) > k else np.zeros(1)
    sm = np.c_[np.convolve(xy[:, 0], np.ones(15) / 15, 'valid'), np.convolve(xy[:, 1], np.ones(15) / 15, 'valid')]
    wig = np.sqrt(np.mean(np.sum((xy[7:7 + len(sm)] - sm) ** 2, axis=1))) if len(sm) else 0.0
    return np.array([sp.std() / med, dang.mean(), np.percentile(dang, 90), np.percentile(acc, 90) / med,
                     med / (size + 1e-6), wig / (size + 1e-6), wig / (med / FPS + 0.05)])


def features_v3(tr, ctx=None):
    """22 v2 features + 7 de-jittered motion features of this window + the same 7 over the 3 s context.
    ctx: the longer history ending with this window (defaults to the window itself, as for whole tracks)."""
    ctx = tr if ctx is None else ctx
    x0 = features(tr); size = x0[5]
    return np.r_[x0, motion_lag(tr['xy'], tr['f'], size), motion_lag(ctx['xy'], ctx['f'], size)]


FEATURE_NAMES = ['bodylen_speed', 'acc90_bodylen', 'area_cv', 'area_flicker', 'aspect_logstd', 'size_med_px', 'p_mean',
                 'p_med', 'p_std', 'p_90', 'p_frac50', 'speed_med', 'speed_cv', 'acc90_rel', 'turn_mean', 'turn_90',
                 'straight', 'contrast_mean', 'contrast_cv', 'flicker_band', 'flicker_peak_hz', 'duration']
_LAG = ['speed_cv', 'turn_mean', 'turn_90', 'acc90_rel', 'bodylen_speed', 'wiggle_per_size', 'wiggle_per_step']
FEATURE_NAMES_V3 = FEATURE_NAMES + [f'{n}_0.4s' for n in _LAG] + [f'{n}_0.4s_3s' for n in _LAG]
