"""Physics-based nuisance-object tests on 3D track state (no learned weights, no dataset tuning).

Each confirmed, range-observable track gets a short state history. From it we decide whether
the object behaves like something that is NOT a powered aircraft:

  ground       P(height < 3 m) > 0.95 under the position uncertainty, and never confidently airborne
               (people, cars, bikes, animals)
  thrown       ballistic: acceleration consistent with (0, 0, -g) and no thrust, short life
               (balls, thrown objects, falling debris)
  balloon      buoyant ascent: steady climb 0.3-5 m/s that never reverses, small acceleration,
               straight horizontal drift, for >= 10 s (helium / party balloons, sky lanterns)

Protection for real drones ("powered-flight latch"): once a track has hovered (|v| < 0.5 m/s while
confidently airborne), made a sustained powered manoeuvre (horizontal acceleration > 2 m/s^2 for
2 s while not descending), levelled off after a climb (|vz| < 0.25 m/s for 2 s at height) or flown down
under control (-3 < vz < -0.5 m/s for 2 s at height), the thrown / balloon labels can
never be applied to it again. An 'ever airborne' latch likewise stops a landing drone from being
relabelled as a ground object; it becomes 'landed' instead.

Labels DEMOTE a track (lower alarm tier, risk capped) - nothing is deleted.
Constants are physical (g, typical helium free-lift climb rates, a 3 m ground band) not fitted to data.
"""
import math
from collections import deque
import logging
import numpy as np
_log = logging.getLogger(__name__)

G = 9.81


class NuisanceConfig:
    ground_band = 3.0          # m: objects confidently below this height are ground objects
    p_ground = 1.645           # one-sided 95% quantile
    airborne_sigmas = 2.0      # height - 2 sigma > ground_band -> airborne
    hover_speed = 0.5          # m/s
    latch_s = 2.0              # s a powered behaviour must persist to set the latch
    manoeuvre_acc = 2.0        # m/s^2 horizontal, while not descending
    ball_win = 0.8             # s window for acceleration fit
    ball_tol = 3.5             # m/s^2 tolerance around (0,0,-g)
    ball_min_frac = 0.6        # fraction of evaluated windows that look ballistic
    ball_max_life = 10.0       # s; thrown objects do not stay up for long
    balloon_min_s = 10.0
    balloon_climb = (0.3, 5.0)
    balloon_acc = 1.5          # m/s^2 median |dv|/1s: gusts move a balloon, but it never brakes/turns hard
    hist_s = 30.0


def _fit_acc(T, X):
    """Least-squares quadratic per axis -> acceleration (3,) and residual rms."""
    t = T - T[-1]
    A = np.c_[np.ones_like(t), t, 0.5 * t * t]
    coef, *_ = np.linalg.lstsq(A, X, rcond=None)
    res = X - A @ coef
    return coef[2], float(np.sqrt(np.mean(res ** 2)))


class NuisanceState:
    def __init__(self):
        self.h = deque()           # (t, pos3, vel3, sigma_z)
        self.airborne_since = None; self.ever_airborne = False
        self.powered = False; self.powered_why = None
        self.hover_since = None; self.man_since = None
        self.ball_eval = 0; self.ball_hit = 0
        self.first_t = None; self.label = None; self.why = ''


class NuisanceClassifier:
    def __init__(self, ground_z=0.0, cfg=None):
        self.cfg = cfg or NuisanceConfig(); self.ground_z = ground_z
        self.state = {}

    def update(self, tid, t, pos, vel, cov):
        c = self.cfg
        s = self.state.setdefault(tid, NuisanceState())
        if s.first_t is None: s.first_t = t
        sz = math.sqrt(max(cov[2, 2], 1e-6))
        s.h.append((t, np.asarray(pos, float), np.asarray(vel, float), sz))
        while s.h and s.h[0][0] < t - c.hist_s: s.h.popleft()
        hgt = pos[2] - self.ground_z
        spd = float(np.linalg.norm(vel))

        # --- latches -------------------------------------------------------------------------
        if hgt - c.airborne_sigmas * sz > c.ground_band:
            s.airborne_since = t if s.airborne_since is None else s.airborne_since
            if t - s.airborne_since >= 1.0: s.ever_airborne = True
        else:
            s.airborne_since = None
        if spd < c.hover_speed and hgt - c.airborne_sigmas * sz > c.ground_band:
            s.hover_since = t if s.hover_since is None else s.hover_since
            if t - s.hover_since >= c.latch_s and not s.powered:
                s.powered = True; s.powered_why = f'hovered {spd:.1f} m/s at {hgt:.0f} m'
        else:
            s.hover_since = None
        # level-off / powered descent: a balloon keeps rising; a drone stops climbing or flies down under control
        vz_now = float(vel[2])
        if hgt - c.airborne_sigmas * sz > c.ground_band:
            if vz_now > c.balloon_climb[0]: s.climbed = True
            if (getattr(s, 'climbed', False) and abs(vz_now) < 0.25) or -3.0 < vz_now < -0.5:
                s.level_since = t if getattr(s, 'level_since', None) is None else s.level_since
                if t - s.level_since >= c.latch_s and not s.powered:
                    s.powered = True
                    s.powered_why = 'stopped climbing at height' if abs(vz_now) < 0.25 else f'controlled descent {vz_now:.1f} m/s'
            else:
                s.level_since = None
        acc = None
        H = [x for x in s.h if x[0] >= t - c.ball_win]
        if len(H) >= 6 and H[-1][0] - H[0][0] >= 0.6 * c.ball_win:
            T = np.array([x[0] for x in H]); P = np.array([x[1] for x in H])
            acc, _ = _fit_acc(T, P)
            ah = float(np.linalg.norm(acc[:2]))
            vz = vel[2]
            if ah > c.manoeuvre_acc and vz > -1.0 and acc[2] > -0.5 * G:
                s.man_since = t if s.man_since is None else s.man_since
                if t - s.man_since >= c.latch_s and not s.powered:
                    s.powered = True; s.powered_why = f'manoeuvred {ah:.1f} m/s^2 horizontally'
            else:
                s.man_since = None
            # ballistic window test
            if hgt > 0.3:
                s.ball_eval += 1
                if np.linalg.norm(acc - np.array([0, 0, -G])) < c.ball_tol:
                    s.ball_hit += 1

        # --- labels --------------------------------------------------------------------------
        life = t - s.first_t
        label, why = None, ''
        if s.label in ('thrown', 'balloon') and not s.powered:
            return s.label, s.why, s                      # sticky: a ball lying on the grass stays 'thrown'
        if hgt + c.p_ground * sz < c.ground_band:
            if s.ever_airborne:
                label, why = 'landed', f'was airborne, now {hgt:.1f} m above ground'
            else:
                label, why = 'ground', f'height {hgt:.1f}±{sz:.1f} m: below {c.ground_band:.0f} m with 95% confidence'
        elif not s.powered:
            if s.ball_eval >= 4 and s.ball_hit / s.ball_eval >= c.ball_min_frac and life <= c.ball_max_life:
                label, why = 'thrown', f'free-fall arc: {100 * s.ball_hit / s.ball_eval:.0f}% of motion matches gravity only, no thrust'
            elif life >= c.balloon_min_s:
                W = [x for x in s.h if x[0] >= t - c.balloon_min_s]
                vz = np.array([x[2][2] for x in W]); V = np.array([x[2] for x in W])
                T = np.array([x[0] for x in W])
                if len(W) >= 10:
                    # acceleration from velocity change over 1 s (EKF velocity is too noisy frame to frame)
                    idx = np.searchsorted(T, T - 1.0); ok = T - T[0] >= 1.0
                    dv = np.linalg.norm(V[ok] - V[idx[ok]], axis=1) / np.maximum(T[ok] - T[idx[ok]], 0.5) if ok.any() else np.array([9.9])
                    hv = V[:, :2]; hs = np.linalg.norm(hv, axis=1)
                    if hs.mean() > 0.5:
                        u = hv.mean(0) / (np.linalg.norm(hv.mean(0)) + 1e-9)
                        straight = float(np.mean(hv @ u) / (hs.mean() + 1e-9)) > 0.9
                    else:
                        straight = True
                    lo, hi = c.balloon_climb
                    if _log.isEnabledFor(10): _log.debug('NUIS %s', ( tid, round(t,1), 'vz', np.percentile(vz,10).round(2), np.percentile(vz,90).round(2), 'acc', round(float(np.median(dv)),2), 'straight', straight, round(float(hs.mean()),2)))
                    if np.percentile(vz, 10) > lo and np.percentile(vz, 90) < hi and float(np.median(dv)) < c.balloon_acc and straight:
                        label, why = 'balloon', f'steady unpowered-looking climb {np.median(vz):.1f} m/s for {c.balloon_min_s:.0f} s, straight drift, no hover'
        s.label, s.why = label, why
        return label, why, s

    def drop(self, tid):
        self.state.pop(tid, None)
