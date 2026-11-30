"""Learned short-term path forecast for a tracked small drone: where it will be in 1 to 20 s, and how sure that is.

Input: the track's recent positions, (t, x, y, z) world metres, most recent last, any spacing. Output: the expected
position at 1, 2, 3, 5, 8, 10, 15 and 20 s ahead with a per-axis spread, and on request a set of smooth possible
paths on a 0.25 s grid (for a fan of paths and for "how likely is it to enter this zone").

Model
    A small neural net (two hidden layers, an ensemble of three) that predicts the correction to a constant-velocity
    extrapolation, in a frame aligned to the present heading (x forward, y left, z up), so it does not matter where
    the drone is or which way it flies. A second net of the same shape predicts the size of the error that is left
    (log of the absolute residual per axis and horizon), which gives the spread. The spread is then scaled on
    separate flights so that one sigma holds 68 % per axis, and the radius of the 50 % and 90 % regions is read
    off those flights instead of assuming a Gaussian (the errors have heavier tails than one).
    Why this and not quantile gradient boosting: 8 horizons x 3 axes x several quantiles is 70+ boosted models,
    each a separate sklearn call of 0.1 to 1 ms, which does not fit in 5 ms per track; a net is three matrix
    products in plain numpy, the weights are a few hundred kB, and one forward pass gives all horizons, so they
    stay consistent with each other. Why a residual on constant velocity: the net only has to learn the part
    physics does not give for free (turns continuing or ending, speed changes, climbs levelling off), and with
    nothing to say it falls back to the plain extrapolation.

Training data
    Simulated flights (``simulate_flight``): multirotor and fixed-wing, with limits taken from published airframe
    figures and flight physics, stated at the constants below. Nothing in the simulator is fitted to a recorded
    flight. Plus, when examples/eth_tracks is there, three recorded flights of one hexacopter (RTK GPS, ETH
    datasets 1, 3 and 4; ``load_rtk``, ``real_cases``), about as many cases as the simulated ones. Both are
    observed the way a tracker reports them (``observe``): position noise, lag from smoothing, gaps.
    The share of recorded flights, the number of epochs and the calibration rule were chosen by leaving one
    recorded flight out and checking on it. Each net is trained without one of the recorded flights, so the
    spread can be set from errors on flights a net has not seen. ETH dataset 2 (examples/eth_clip, eth_long) is
    the test: it is not used for training or for choosing any setting.
    The recorded flights are one airframe, one site and few pilots: what they teach beyond 10 s (a drone that
    stays in its area and comes back) is true there and not of a drone in transit; the simulated flights hold
    against that, and on them the forecast is as good as without the recorded ones.

Long memory (in the code, off in the shipped weights)
    The nets read the last 3 s of a track. ``_long_features`` adds what up to 15 s of it say (turn rate over 2.4, 5
    and 10 s, how long the present turn has lasted and how steady it has been, speed and climb against their recent
    mean, the best circle through the last 5 and 10 s, straightness); ``train(long=True)`` uses them and writes
    weights that say so, and ``Forecaster`` then reads up to LONG_S of the history it is given. Tried on 28.11.,
    choosing by leaving one recorded flight out: over all tracks the error against constant turn did not move
    (within 1 %, which is what a different random start does), on tracks with 10 s or more of history it was 0 to
    2.5 % lower, inside a turn that had lasted 4 s or more 3 to 6 % lower, and in one of the two fold models a
    drone flying straight for 12 s was forecast shorter than from its last 3 s. Correcting a constant-turn path
    instead of a constant-velocity one (``ct``) was 3 to 5 % worse. So the shipped weights are trained without it.

Several futures (in the code, off in the shipped weights)
    A net trained with squared error answers with the average of what may happen, and in a turn that average lies
    inside the circle, where the drone never is. ``train(modes=k)`` trains instead: mode 0, the constant-turn path
    itself (not learned, so "it just keeps turning" is always among the answers), k learned paths (one net with k
    heads, winner-takes-all: per case only the head closest to the truth learns, the others get a small share
    early on so none is left empty; the heads start apart, at straight on, left turn, right turn and braking),
    a classifier that says how likely each mode is to be the closest one, a spread per mode and a spread for the
    one answer. ``Forecaster.predict`` then gives ``modes``, ``mode_p``, ``mode_sigma``, ``mode_top`` and takes
    as ``mean`` the mode with the most probability near it; ``sample_paths`` draws every path from one of the modes.
    Tried on 28.11. with k = 4, leaving one recorded flight out, two random starts. The set of modes is good: the
    closest of the five is off by 13 to 15 m at 5 s and 28 to 32 m at 10 s where the one-answer model is off by
    18 to 22 m and 44 to 47 m. But 3 s of track do not say which mode it will be: the classifier rarely gives one
    more than 0.4, and the most likely mode as the single answer is 2 to 9 % worse on one held-out flight (the
    two random starts differ by up to 6 %) and 9 to 13 % worse on the other; trained on everything it also puts
    a drone flying straight at 6 m/s only 35 m ahead after 10 s. The average is simply the best single guess
    when no future stands out. A steady 12 s orbit gets 0.1 to 0.5 for "keeps turning": in the recorded flights a
    turn that is under way lasts another 5 s in one case in ten, in the simulated ones in three in ten, so that
    is what the data say. So the shipped weights stay the one-answer model; what the modes are good for is the fan
    of paths and the likelihood of entering a zone, not the middle line.

Limits
    The forecast extrapolates motion; it does not know what the pilot intends, where the ground or a building is,
    or what the site looks like. With less than 1 s of history it is constant velocity with a wide spread.
    Inference uses numpy only; scikit-learn is needed for training (``train``), not for ``Forecaster``.
"""
from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np

HORIZONS = np.array([1.0, 2.0, 3.0, 5.0, 8.0, 10.0, 15.0, 20.0])
HISTORY_S = 3.0        # how much of the track the short features look at
LONG_S = 15.0          # how much of it the long-memory features look at, when there is that much
MIN_HISTORY_S = 1.0    # below this (or under 4 points) the answer is constant velocity with a wide spread
DT = 0.1               # simulator and observation step (10 Hz)
PATH_STEP_S = 0.25
PATH_T = np.arange(0.0, 20.0 + 1e-9, PATH_STEP_S)
LAGS = np.arange(1, 16) * 0.2      # the history is read at these ages (s)
WEIGHTS = Path(__file__).parent / 'models' / 'forecast.npz'
REAL_TRACKS = Path(__file__).resolve().parents[1] / 'examples' / 'eth_tracks'      # recorded flights for training
G = 9.81

# Simulator limits. Sources are public airframe data and flight physics, not the bundled clip.
# Multirotor top speed: small camera drones fly 5 to 8 m/s in their slow modes, 15 to 21 m/s in sport mode
# (DJI Mini / Air / Mavic data sheets); racing and FPV frames reach 30 to 40 m/s.
MR_VMAX = (4.0, 20.0)
MR_FAST_SHARE, MR_FAST_VMAX = 0.1, (20.0, 35.0)
# Multirotor horizontal acceleration is g*tan(tilt); attitude limits are 12 to 35 degrees in normal and sport modes.
MR_TILT_DEG = (12.0, 35.0)
MR_TAU_S = (0.3, 1.0)              # velocity response time of the flight controller's velocity loop
MR_CLIMB = (2.0, 8.0)              # m/s up; data sheets give 3 to 8
MR_SINK = (1.5, 6.0)               # m/s down; data sheets give 2 to 6 (limited to stay out of the own downwash)
# Fixed wing: small electric airframes (1 to 3 m span) stall around 9 to 16 m/s and top out at 1.5 to 2.2 x that.
FW_SHARE = 0.3
FW_VSTALL = (9.0, 16.0)
FW_VMAX_FACTOR, FW_VMAX_CAP = (1.5, 2.2), 35.0
# A coordinated turn has turn rate g*tan(bank)/speed; autopilots limit bank to 25 to 50 degrees.
FW_BANK_DEG = (25.0, 50.0)
FW_ROLL_TAU_S = (0.4, 1.0)         # time to roll into a turn
FW_CLIMB = (2.0, 5.0)              # m/s either way
FW_ACC = (1.0, 3.0)                # m/s^2 along the flight path
# Gusts: low-altitude turbulence has a standard deviation of roughly a tenth of the mean wind (MIL-F-8785C, Dryden),
# so 0 to 2 m/s covers calm to a 20 m/s wind; correlation time 1 to 6 s at these speeds and heights.
GUST_SD = (0.0, 2.0)
GUST_TAU_S = (1.0, 6.0)
ALTITUDE = (2.0, 120.0)            # m above ground; 120 m is the EU / FAA ceiling for the open category
# Tracker view: position error 0.1 to 1.5 m per axis (multi-camera triangulation near to far), partly correlated in
# time, optionally smoothed (which is what makes a tracker's position and velocity lag), with dropouts.
OBS_NOISE_M = (0.1, 1.5)
# Recorded flights (RTK GPS, 5 Hz): how they are cleaned before use, see load_rtk.
REAL_HZ = 5.0
REAL_GLITCH_ACC = 20.0             # m/s^2; twice what a 60 degree tilt gives, a sample needing more is a GPS jump
REAL_GAP_S = 1.0                   # shorter holes are bridged by the spline, longer ones split the flight
REAL_STILL_MPS, REAL_STILL_S, REAL_STILL_KEEP_S = 0.3, 10.0, 3.0
REAL_MIN_S = 30.0
REAL_PASSES = 10                   # passes over each recorded flight; chosen on held-out flights, see train
PATH_VMAX = 40.0                   # m/s; no sampled path is faster than the fastest simulated airframe with a gust behind it


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


# ------------------------------------------------------------------------------------------------- simulator

def simulate_flight(rng, duration_s: float = 48.0) -> np.ndarray:
    """One flight, true positions (n, 3) at 10 Hz. A chain of segments: straight transit, legs to waypoints
    (flown through or stopped at), orbit, hover (multirotor), hand-flown stick inputs; each with its own cruise
    speed and, in a third of the segments, a climb or descent to a new height. Gusts push it around throughout."""
    n = int(round(duration_s / DT)) + 1
    u = rng.uniform
    fixed = rng.random() < FW_SHARE
    if fixed:
        v_lo = u(*FW_VSTALL)
        v_hi = min(v_lo * u(*FW_VMAX_FACTOR), FW_VMAX_CAP)
        a_lat, a_long, tau = G * math.tan(math.radians(u(*FW_BANK_DEG))), u(*FW_ACC), u(*FW_ROLL_TAU_S)
        up, down = u(*FW_CLIMB), u(*FW_CLIMB)
    else:
        v_lo = 0.0
        v_hi = u(*MR_FAST_VMAX) if rng.random() < MR_FAST_SHARE else u(*MR_VMAX)
        a_lat = a_long = G * math.tan(math.radians(u(*MR_TILT_DEG)))
        tau, up, down = u(*MR_TAU_S), u(*MR_CLIMB), u(*MR_SINK)
    g_sd, g_tau = u(*GUST_SD), u(*GUST_TAU_S)
    g_push = 1.0 if fixed else u(0.2, 1.0)      # a multirotor in position hold fights part of the gust
    gn = (rng.standard_normal((n, 3)) * g_sd * math.sqrt(2 * DT / g_tau)).tolist()
    gx = gy = gz = 0.0

    def cruise():
        return u(1.1 * v_lo, v_hi) if fixed else v_hi * u(0.15, 1.0)

    x = y = 0.0
    z = zt = u(ALTITUDE[0], 100.0)
    psi = hc = u(-math.pi, math.pi)
    c = cruise()
    s = c if (fixed or rng.random() < 0.7) else 0.0
    vx, vy, vz, om = s * math.cos(psi), s * math.sin(psi), 0.0, 0.0
    vfrac = 1.0
    mode, t_end, t_stick, t_speed = '', -1.0, 0.0, u(5, 25)
    wx = wy = cx = cy = rad = 0.0
    turn_dir, wc, stop, chain = 1.0, 0.0, False, False
    out = np.empty((n, 3))
    for k in range(n):
        out[k] = (x, y, z)
        t = k * DT
        if not fixed:
            s = math.hypot(vx, vy)
            if s > 0.5:
                psi = math.atan2(vy, vx)
        if t >= t_end:
            r = rng.random()
            if chain and r < 0.7:
                mode = 'goto'
            elif fixed:
                mode = 'hold' if r < 0.3 else 'goto' if r < 0.6 else 'orbit' if r < 0.8 else 'manual'
            else:
                mode = ('hold' if r < 0.2 else 'goto' if r < 0.55 else 'orbit' if r < 0.67 else
                        'hover' if r < 0.75 else 'manual')
            chain = False
            if rng.random() < 0.5:
                c = cruise()
            if rng.random() < 0.35:
                zt = min(max(z + rng.normal(0, 15.0), ALTITUDE[0]), ALTITUDE[1])
                vfrac = u(0.3, 1.0)
            elif rng.random() < 0.5:
                zt = z
            if mode == 'hold':
                hc, t_end = psi + rng.normal(0, 0.3), t + u(4, 20)
            elif mode == 'goto':
                b = psi + (rng.normal(0, 1.0) if rng.random() < 0.75 else u(-math.pi, math.pi))
                d = max(c, 2.0) * u(3, 15)
                wx, wy, t_end = x + d * math.cos(b), y + d * math.sin(b), t + 40.0
                stop = (not fixed) and rng.random() < 0.45
            elif mode == 'orbit':
                rad = max(u(5, 80), 1.3 * c * c / a_lat)
                turn_dir = 1.0 if rng.random() < 0.5 else -1.0
                cx, cy = x - turn_dir * rad * math.sin(psi), y + turn_dir * rad * math.cos(psi)
                t_end = t + u(8, 30)
            elif mode == 'hover':
                t_end = t + u(2, 10)
            else:
                hc, t_end, t_stick = psi, t + u(5, 25), t
        if t >= t_speed:        # speed change in the middle of whatever it is doing
            c, t_speed = cruise(), t + u(5, 25)
        sc = c
        if mode == 'goto':
            dx, dy = wx - x, wy - y
            d = math.hypot(dx, dy)
            hc = math.atan2(dy, dx)
            if stop:
                sc = min(c, 0.7 * math.sqrt(2 * a_long * d))
                if d < 1.0:
                    mode, t_end = 'hover', t + u(2, 8)
            elif d < max(3.0, 0.8 * s):
                t_end, chain = t, True
        elif mode == 'orbit':
            dx, dy = x - cx, y - cy
            r_now = math.hypot(dx, dy)
            hc = math.atan2(dy, dx) + turn_dir * (math.pi / 2 + math.atan((r_now - rad) / (0.5 * rad)))
        elif mode == 'hover':
            sc = 0.0
        elif mode == 'manual':
            if t >= t_stick:    # a new stick position: straight on 40 % of the time, else a turn the airframe can fly
                w_max = 0.8 * a_lat / max(c, 1.0 if not fixed else v_lo)
                wc = 0.0 if rng.random() < 0.4 else min(max(rng.normal(0, 0.4), -w_max), w_max)
                if rng.random() < 0.3:
                    c = cruise()
                t_stick = t + u(0.5, 4.0)
            hc += wc * DT
        if fixed:
            sc = min(max(sc, v_lo), v_hi)
            w_max = a_lat / max(s, v_lo)
            om += (min(max(1.5 * _wrap(hc - psi), -w_max), w_max) - om) * DT / tau
            psi += om * DT
            s += min(max(sc - s, -a_long), a_long) * DT
            vx, vy = s * math.cos(psi), s * math.sin(psi)
        else:
            ax, ay = (sc * math.cos(hc) - vx) / tau, (sc * math.sin(hc) - vy) / tau
            a = math.hypot(ax, ay)
            if a > a_lat:
                ax, ay = ax * a_lat / a, ay * a_lat / a
            vx, vy = vx + ax * DT, vy + ay * DT
        vz += (min(max((zt - z) / 1.5, -down * vfrac), up * vfrac) - vz) * DT / 0.5
        e = gn[k]
        gx, gy, gz = gx - gx * DT / g_tau + e[0], gy - gy * DT / g_tau + e[1], gz - gz * DT / g_tau + 0.5 * e[2]
        x, y = x + (vx + g_push * gx) * DT, y + (vy + g_push * gy) * DT
        z = max(z + (vz + g_push * gz) * DT, 0.5)
    return out


def observe(truth: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    """The flight as a tracker reports it: (times, positions). Noise of 0.1 to 1.5 m per axis (log-uniform), part
    of it correlated over 0.3 to 2 s; in 60 % of flights smoothed with an alpha-beta filter, so position and the
    velocity derived from it lag in turns; a few gaps of 0.3 to 2 s and single dropped frames."""
    n = len(truth)
    t = np.arange(n) * DT
    sd = math.exp(rng.uniform(math.log(OBS_NOISE_M[0]), math.log(OBS_NOISE_M[1])))
    sd3 = sd * np.array([1.0, 1.0, rng.uniform(0.7, 1.5)])
    rho, ctau = rng.uniform(0.0, 0.7), rng.uniform(0.3, 2.0)
    white = rng.standard_normal((n, 3))
    drive = rng.standard_normal((n, 3))
    a = math.exp(-DT / ctau)
    slow = np.empty((n, 3))
    slow[0] = drive[0]
    for k in range(1, n):
        slow[k] = a * slow[k - 1] + math.sqrt(1 - a * a) * drive[k]
    obs = truth + sd3 * (math.sqrt(1 - rho) * white + math.sqrt(rho) * slow)
    if rng.random() < 0.6:
        al = rng.uniform(0.3, 0.9)
        be = al * al / (2 - al)
        p, v = obs[0].copy(), np.zeros(3)
        for k in range(1, n):
            p = p + v * DT
            r = obs[k] - p
            p = p + al * r
            v = v + be / DT * r
            obs[k] = p
    keep = rng.random(n) >= rng.uniform(0.0, 0.15)
    for _ in range(rng.poisson(1.5 * n * DT / 48.0)):
        i = rng.integers(0, n)
        keep[i:i + int(rng.uniform(0.3, 2.0) / DT)] = False
    return t[keep], obs[keep]


def _cut(truth: np.ndarray, rng, short: bool = False, long: bool = False) -> list[tuple]:
    """Cases from one flight (true positions at 10 Hz): observed as a tracker would, then about one case a second.
    long: histories of up to LONG_S instead of HISTORY_S, for the long-memory features."""
    steps = np.round(HORIZONS / DT).astype(int)
    cases = []
    t, obs = observe(truth, rng)
    last = len(truth) - 1 - steps[-1]
    k = int(rng.integers(3, 14))
    while k <= last:
        j = int(np.searchsorted(t, k * DT + 1e-6))      # points up to and including step k
        if j >= 2 and k * DT - t[j - 1] < 0.45:        # a track that is being seen right now
            if long and not short:
                # a third young tracks (1 to 3 s, the same share as without the long memory), a fifth in between,
                # the rest all there is up to LONG_S (early in a flight that is less: the track is only that old)
                r = rng.random()
                span = LONG_S if r < 0.45 else rng.uniform(HISTORY_S, LONG_S) if r < 0.67 else rng.uniform(1, 3)
            else:
                span = rng.uniform(0.15, 0.95) if short else HISTORY_S if rng.random() < 0.67 else rng.uniform(1, 3)
            i = int(np.searchsorted(t, t[j - 1] - span - 1e-6))
            k0 = int(round(t[j - 1] / DT))
            if j - i >= 2 and k0 <= last:
                cases.append((t[i:j].copy(), obs[i:j].copy(), truth[k0 + steps]))
        k += int(rng.integers(7, 14))
    return cases


def simulated_cases(n_flights: int, seed: int, short: bool = False, long: bool = False) -> list[tuple]:
    """[(history times, history positions, true positions at HORIZONS)] from n_flights simulated flights, about one
    case a second. A third of the histories are cut to 1 to 3 s, as for a young track; short=True cuts all of them
    to under 1 s (for the spread of the fallback); long=True lets the others reach back up to LONG_S."""
    rng = np.random.default_rng(seed)
    cases = []
    for _ in range(n_flights):
        cases += _cut(simulate_flight(rng), rng, short, long)
    return cases


# ------------------------------------------------------------------------------------------------- real flights

def load_rtk(path, rate_hz: float = REAL_HZ) -> tuple[list[tuple], dict]:
    """One recorded flight (text, rows of x y z in metres at rate_hz, optionally led by the sample number; lines
    starting with # are skipped) as flying stretches [(times, positions)], plus what was removed. Read as plain
    numbers only. Cleaning: samples that sit off the line between their neighbours by more than REAL_GLITCH_ACC
    could explain (single-sample jumps, a frozen value flickering in) are dropped; the track is split where more
    than REAL_GAP_S is missing; stretches where the drone does not move (under REAL_STILL_MPS for longer than
    REAL_STILL_S: on the ground before take-off, after landing) are cut out except REAL_STILL_KEEP_S at each end,
    so starting from rest and coming to rest stay in; stretches under REAL_MIN_S are too short for a 20 s case."""
    a = np.loadtxt(path, comments='#', ndmin=2)
    t = (a[:, 0] if a.shape[1] == 4 else np.arange(len(a))) / rate_hz
    p = a[:, -3:]
    info = dict(samples=len(p), seconds=float(t[-1] - t[0]), glitches=0, gaps=0)
    while len(p) > 2:       # worst glitch first, then look again: one bad sample also makes its neighbours look bad
        w = (t[1:-1] - t[:-2]) / (t[2:] - t[:-2])
        dev = np.linalg.norm(p[1:-1] - p[:-2] - w[:, None] * (p[2:] - p[:-2]), axis=1)
        dev = dev - 0.5 * REAL_GLITCH_ACC * (t[1:-1] - t[:-2]) * (t[2:] - t[1:-1])
        k = int(np.argmax(dev))
        if dev[k] <= 0:
            break
        t, p = np.delete(t, k + 1), np.delete(p, k + 1, 0)
        info['glitches'] += 1
    half = int(round(rate_hz))      # speed over about 2 s, from positions a second either side
    lo, hi = np.maximum(np.arange(len(t)) - half, 0), np.minimum(np.arange(len(t)) + half, len(t) - 1)
    still = np.linalg.norm(p[hi] - p[lo], axis=1) / np.maximum(t[hi] - t[lo], 1e-6) < REAL_STILL_MPS
    keep = np.ones(len(t), bool)
    edge = np.flatnonzero(np.diff(np.concatenate([[False], still, [False]]).astype(int)))
    for i, j in zip(edge[::2], edge[1::2]):     # still from sample i up to j - 1
        if t[j - 1] - t[i] > REAL_STILL_S:
            keep[i:j] = (t[i:j] < t[i] + REAL_STILL_KEEP_S if i > 0 else False) | \
                        (t[i:j] > t[j - 1] - REAL_STILL_KEEP_S if j < len(t) else False)
    gap = np.diff(t) > REAL_GAP_S + 1e-6
    cut = np.flatnonzero(gap | ~keep[1:] | ~keep[:-1]) + 1
    info['gaps'] = int(gap.sum())
    parts = []
    for i, j in zip(np.concatenate([[0], cut]), np.concatenate([cut, [len(t)]])):
        if keep[i] and t[j - 1] - t[i] >= REAL_MIN_S:
            parts.append((t[i:j] - t[i], p[i:j].copy()))
    info.update(parts=len(parts), kept_seconds=float(sum(q[0][-1] for q in parts)))
    return parts, info


def real_flights(folder=None) -> dict:
    """{file stem: flying stretches} of every *_rtk.txt in the folder (examples/eth_tracks); {} if there is none."""
    return {f.stem: load_rtk(f)[0] for f in sorted(Path(folder or REAL_TRACKS).glob('*_rtk.txt'))}


def real_cases(parts: list[tuple], n_passes: int, seed: int, short: bool = False, augment: bool = True,
               long: bool = False) -> list[tuple]:
    """Cases from recorded flights, built the way the simulated ones are (``_cut``: tracker noise, lag, gaps, about
    one case a second). Each pass over the stretches draws new noise and new moments, mirrors left / right in half
    of the passes and plays the flight 10 % slower to 10 % faster (speeds change with it, accelerations by up to
    20 %: inside what the same airframe does). Not played backwards: a drone brakes, sinks and rolls out of a turn
    differently from how it speeds up, climbs and rolls in. The 5 Hz samples are joined by a cubic spline.
    augment=False keeps side and speed as flown (for checking on a flight that was held out)."""
    from scipy.interpolate import CubicSpline
    rng = np.random.default_rng(seed)
    cases = []
    for _ in range(n_passes):
        for t, p in parts:
            k, flip = rng.uniform(0.9, 1.1), rng.random() < 0.5
            if not augment:
                k, flip = 1.0, False
            truth = CubicSpline(t, p)(np.arange(0.0, t[-1] / k + 1e-9, DT) * k)
            if flip:
                truth[:, 1] = -truth[:, 1]
            cases += _cut(truth, rng, short, long)
    return cases


def track_cases(t, pos, noise_m: float = 0.0, rng=None, rate_hz: float = 10.0, every_s: float = 0.2,
                history_s: float = HISTORY_S) -> list[tuple]:
    """Cases from one recorded flight (true times and positions): resampled to rate_hz, white noise of noise_m per
    axis added to what the forecaster sees, one case every every_s with up to history_s of track. Horizons past the
    end of the flight are NaN."""
    t, pos = np.asarray(t, float), np.asarray(pos, float)
    g = np.arange(t[0], t[-1] + 1e-9, 1.0 / rate_hz)
    p = np.stack([np.interp(g, t, pos[:, k]) for k in range(3)], 1)
    obs = p + (noise_m * rng.standard_normal(p.shape) if noise_m > 0 else 0.0)
    cases = []
    for j in range(2, len(g) + 1, max(1, int(round(every_s * rate_hz)))):
        i = int(np.searchsorted(g, g[j - 1] - history_s - 1e-6))
        ft = g[j - 1] + HORIZONS
        fut = np.stack([np.interp(ft, t, pos[:, k]) for k in range(3)], 1)
        fut[ft > t[-1] + 1e-6] = np.nan
        cases.append((g[i:j].copy(), obs[i:j].copy(), fut))
    return cases


# ------------------------------------------------------------------------------------------------- features

def _fit(tau, d):
    """Least-squares line through positions d at times tau: (velocity, position at tau = 0)."""
    tm, dm = tau.mean(), d.mean(0)
    tc = tau - tm
    den = float(tc @ tc)
    if den < 1e-6:
        return np.zeros(3), dm
    v = (tc @ d) / den
    return v, dm - v * tm


def _window(history, span: float = HISTORY_S):
    """The last span seconds of a history as (seconds before now <= 0, positions relative to the last point, last point)."""
    h = np.asarray(history, float).reshape(-1, 4)
    t = h[:, 0]
    i = int(np.searchsorted(t, t[-1] - span - 1e-6))
    return t[i:] - t[-1], h[i:, 1:] - h[-1, 1:], h[-1, 1:]


def _usable(tau) -> bool:
    return len(tau) >= 4 and -tau[0] >= MIN_HISTORY_S - 1e-6


def _recent(history, long: bool):
    """(seconds before now, positions relative to the last point, last point, index where the last HISTORY_S begin,
    enough history for the net?). With long the window reaches back LONG_S; whether there is enough history is
    asked of the last HISTORY_S alone, as it was before the long memory."""
    tau, d, p0 = _window(history, LONG_S if long else HISTORY_S)
    i0 = int(np.searchsorted(tau, -HISTORY_S - 1e-6))
    return tau, d, p0, i0, _usable(tau[i0:])


def _features(tau, d, long: bool = False):
    """(features, heading, speed over ground, climb, turn rate for the constant-turn base). Heading and velocity are
    the line fit through the last second (at least 3 points). Everything in the feature vector is in the heading
    frame, relative to the last point. tau, d may reach back LONG_S; the short features read the last HISTORY_S of
    it, and with long=True the long-memory features (``_long_features``) are appended."""
    i0 = int(np.searchsorted(tau, -HISTORY_S - 1e-6))
    tau_l, d_l = tau, d
    tau, d = tau[i0:], d[i0:]
    n = len(tau)
    i1 = min(int(np.searchsorted(tau, -1.0 - 1e-6)), n - 3)
    v, _ = _fit(tau[i1:], d[i1:])
    yaw = math.atan2(v[1], v[0])
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    dh = d @ rot
    v1, o1 = _fit(tau[i1:], dh[i1:])
    i2 = int(np.searchsorted(tau, -2.0 - 1e-6))
    ok2 = i1 - i2 >= 2 and tau[i1 - 1] - tau[i2] >= 0.3
    v2 = _fit(tau[i2:i1], dh[i2:i1])[0] if ok2 else v1
    ok3 = i2 >= 2 and tau[i2 - 1] - tau[0] >= 0.3
    v3 = _fit(tau[:i2], dh[:i2])[0] if ok3 else v2
    # turn rate the way the hand-set model measures it (heading of the last second against the one before), from fits
    turn, ok_turn = 0.0, 0.0
    if ok2 and math.hypot(v1[0], v1[1]) > 0.3 and math.hypot(v2[0], v2[1]) > 0.3:
        gap = tau[i1:].mean() - tau[i2:i1].mean()
        turn, ok_turn = _wrap(math.atan2(v1[1], v1[0]) - math.atan2(v2[1], v2[0])) / max(gap, 0.3), 1.0
    # quadratic through the whole window: smoothed position now, velocity now, half the acceleration, and what is
    # left over (an estimate of the tracker's noise)
    a = np.stack([np.ones(n), tau, tau * tau], 1)
    q = np.linalg.lstsq(a, dh, rcond=None)[0]
    res = dh - a @ q
    noise_xy = math.sqrt(float((res[:, :2] ** 2).mean()))
    noise_z = math.sqrt(float((res[:, 2] ** 2).mean()))
    dur = -tau[0]
    lag = -LAGS[::-1]
    parts = [
        (v1[0], v1[2]), o1, v2, v3, q.ravel(), (noise_xy, noise_z, turn, ok_turn, float(ok2), float(ok3)),
        np.interp(lag, tau, dh[:, 0]), np.interp(lag, tau, dh[:, 1]), np.interp(lag, tau, dh[:, 2]),
        LAGS[::-1] <= dur + 0.05, (dur, n / (10.0 * dur + 1.0), float(np.diff(tau).max()))]
    # turn rate for the constant-turn hypothesis: the same again over 2 s (first third of the window against the
    # last second), averaged with the one above; both are exact on a steady circle and the pair is less noisy
    om = turn
    if ok_turn and ok3 and math.hypot(v3[0], v3[1]) > 0.3:
        gap = tau[i1:].mean() - tau[:i2].mean()
        om = 0.5 * (turn + _wrap(math.atan2(v1[1], v1[0]) - math.atan2(v3[1], v3[0])) / max(gap, 0.6))
    if long:
        fl, om = _long_features(tau_l, d_l @ rot if i0 else dh, float(v1[0]), noise_xy)
        parts.append(fl)
    return np.concatenate(parts), yaw, float(v1[0]), float(v1[2]), om


# Long memory. The last LONG_S of the track, averaged into half-second pieces (that takes most of the tracker's
# noise out), and from those pieces what the short features cannot see: how long a turn has been going on, whether
# the drone has been circling, cruising or slowing down, and where it has been.
_BIN_S = 0.5
_NBIN = int(round(LONG_S / _BIN_S))
_GRID = -np.arange(_NBIN * 5 - 1, -1, -1) * (_BIN_S / 5)
_K2, _K5, _K10 = 3, 8, 18      # headings (one every 0.5 s) in the windows that need 2.4, 4.9 and 9.9 s of track
N_LONG = 26
CT_MAX = 0.8                   # rad/s, the same limit the console's constant-turn model has
CT_LAG_S = 0.5                 # age of the heading the constant-turn mode starts from, see _ct


_MASK = np.array([[float(i >= _K10 - k) for i in range(_K10)] for k in (_K2, _K5, _K10)])
_T = np.arange(_K10) * _BIN_S


def _slopes(h, w) -> np.ndarray:
    """Turn rates (rad/s) over the three windows at once: slope of the headings h (one every _BIN_S, oldest first,
    the newest _K10 at most) with weights w. A weighted line fit, then once more with the samples that sit far off
    the line weighted down (Huber), so one bad heading does not tip it. A window longer than h gives a number that
    means nothing; the caller does not read it."""
    m = len(h)
    t = _T[:m]
    wk = _MASK[:, _K10 - m:] * w
    sl = np.zeros(3)
    for again in (True, False):
        sw = np.maximum(wk.sum(1), 1e-9)
        tc = t - ((wk @ t) / sw)[:, None]
        hc = h - ((wk @ h) / sw)[:, None]
        wt = wk * tc
        den = (wt * tc).sum(1)
        sl = np.where(den > 1e-6, (wt * hc).sum(1) / np.maximum(den, 1e-6), 0.0)
        if again:
            r = np.abs(hc - sl[:, None] * tc)
            lim = 1.5 * (wk * r).sum(1) / sw + 0.02
            wk = wk * np.minimum(1.0, lim[:, None] / np.maximum(r, 1e-9))
    return np.clip(sl, -1.5, 1.5)


def _circle(p):
    """Best-fit circle through points (n, 2), Taubin's algebraic fit (Newton on its characteristic polynomial, as in
    Chernov's reference code): (centre x, centre y, radius, rms distance of the points from the circle, path length
    along the points). Unlike the simpler Kasa fit it does not shrink the circle when the points cover a short,
    noisy arc; points on a line give a radius of 1e6 and a centre at the points' own centre."""
    n = len(p)
    m = p.sum(0) / n
    q = p - m
    x, y = q[:, 0], q[:, 1]
    z = x * x + y * y
    mxx, mxy, myy = float(x @ x) / n, float(x @ y) / n, float(y @ y) / n
    mxz, myz, mzz = float(x @ z) / n, float(y @ z) / n, float(z @ z) / n
    mz = mxx + myy
    cov = mxx * myy - mxy * mxy
    var = mzz - mz * mz
    a3, a2 = 4.0 * mz, -3.0 * mz * mz - mzz
    a1 = var * mz + 4.0 * cov * mz - mxz * mxz - myz * myz
    a0 = mxz * (mxz * myy - myz * mxy) + myz * (myz * mxx - mxz * mxy) - var * cov
    r0, y0 = 0.0, a0
    for _ in range(12):
        dy = a1 + r0 * (2.0 * a2 + 3.0 * a3 * r0)
        if dy == 0.0:
            break
        r1 = r0 - y0 / dy
        y1 = a0 + r1 * (a1 + r1 * (a2 + r1 * a3))
        if r1 == r0 or not math.isfinite(r1) or abs(y1) >= abs(y0):
            break
        r0, y0 = r1, y1
    det = r0 * r0 - r0 * mz + cov
    st = q[1:] - q[:-1]
    path = float(np.sqrt((st * st).sum(1)).sum())
    if abs(det) < 1e-12 * (mz * mz + 1e-12):
        return float(m[0]), float(m[1]), 1e6, math.sqrt(max(0.5 * (mz - math.sqrt(max(mz * mz - 4.0 * cov, 0.0))), 0.0)), path
    cx, cy = 0.5 * (mxz * (myy - r0) - myz * mxy) / det, 0.5 * (myz * (mxx - r0) - mxz * mxy) / det
    r = math.sqrt(cx * cx + cy * cy + mz)
    e = np.sqrt((x - cx) ** 2 + (y - cy) ** 2) - r
    return cx + float(m[0]), cy + float(m[1]), r, math.sqrt(float(e @ e) / n), path


def _long_features(tau, dh, speed: float, noise_xy: float):
    """(N_LONG long-memory features, turn rate for the constant-turn base). tau, dh: up to LONG_S of track in the
    heading frame. Every group has a flag saying whether the track is old enough for it; where it is not, the
    group is zero, so a young track looks to the net exactly as it did before there was a long memory.

     0      seconds of track used (up to LONG_S)
     1..3   flags: track covers 2.4 / 4.9 / 9.9 s
     4..6   turn rate over the last 2.4 / 4.9 / 9.9 s (rad/s, left positive): slope of heading against time.
            The short one says what it is doing now, the long ones whether that is a lasting turn or a wiggle.
            (Under 2 s there is nothing to fit that the short features do not have: two headings a second apart.)
     7      spread of the turn rate over 9.9 s: small in a steady orbit or a straight leg, large when hand-flown
     8, 9   share of the 9.9 s spent turning left / right: an orbit is all one way, a search pattern is both
    10      how long it has been turning the way it turns now (s, over all the track there is); 11 how long it
            has been flying straight. A turn that has lasted 8 s is an orbit and goes on; one that began a second
            ago may be a corner.
    12, 13  speed now minus the mean speed of the last 4.9 / 9.9 s: braking to a hover or speeding up
    14, 15  spread and minimum of the speed over 9.9 s: cruising, or stop and go
    16, 17  climb rate over 2 and 9.5 s: a lasting climb goes on, a bump in height does not
    18, 19  curvature (1 / radius, left positive) and misfit (m) of the best circle through the last 4.7 s
    20..23  the same through 9.7 s, and where its centre is (m, heading frame, fading out beyond a radius of
            150 m): with a small misfit the drone is on an orbit and the centre says where the orbit takes it
    24, 25  straightness over 4.7 / 9.7 s: distance made good over path flown; 1 is a transit, near 0 a loiter

    Tried and left out, because the held-out flights were forecast no better with them: where the drone was 5, 10
    and 15 s ago and the centre of its last 10 to 15 s of track. They are also the features that describe the
    site and not the flying."""
    f = np.zeros(N_LONG)
    dur = float(-tau[0])
    nb = min(_NBIN, int((dur + 0.15) / _BIN_S))      # complete half-second pieces
    f[0] = min(dur, LONG_S)
    if nb < _K2 + 2:
        return f, 0.0
    g = np.empty((len(_GRID), 3))
    for k in range(3):
        g[:, k] = np.interp(_GRID, tau, dh[:, k])
    b = (g.reshape(_NBIN, 5, 3).sum(1) * 0.2)[_NBIN - nb:]      # oldest first; the newest is centred 0.2 s ago
    u = b[2:] - b[:-2]                                  # velocity over 1 s, one every 0.5 s, the newest 0.7 s ago
    s2 = u[:, 0] * u[:, 0] + u[:, 1] * u[:, 1]
    sp = np.sqrt(s2)
    wt = s2 / (s2 + (0.3 + noise_xy) ** 2)              # a heading means little when the drone hardly moves
    th = np.arctan2(u[:, 1], u[:, 0])
    inc = (th[1:] - th[:-1] + math.pi) % (2 * math.pi) - math.pi
    wi = np.minimum(wt[1:], wt[:-1])
    inc[wi < 0.2] = 0.0                                 # through a hover the heading is held
    hd = np.zeros(len(u))
    np.cumsum(inc, out=hd[1:])
    rate = inc / _BIN_S
    ok5, ok10 = nb >= _K5 + 2, nb >= _K10 + 2
    f[1], f[2], f[3] = 1.0, float(ok5), float(ok10)
    sl = _slopes(hd[-_K10:], wt[-_K10:])
    om = float(sl[0])
    f[4] = om
    # how long the present turn (or the present straight flight) has lasted, over all the track there is
    rs = rate.copy()
    if len(rs) >= 3:
        rs[1:-1] = (rate[:-2] + rate[1:-1] + rate[2:]) / 3.0
    now = 1 if om > 0.04 else -1 if om < -0.04 else 0
    other = np.flatnonzero((rs <= 0.04) if now > 0 else (rs >= -0.04) if now < 0 else (np.abs(rs) > 0.04))
    f[10 if now else 11] = (len(rs) - 1 - int(other[-1]) if len(other) else len(rs)) * _BIN_S
    f[16] = (b[-1, 2] - b[-5, 2]) / 2.0
    if ok5:
        f[5] = sl[1]
        f[12] = speed - float(sp[-_K5:].sum()) / _K5
        p = b[-10:, :2]
        cx, cy, r, res, path = _circle(p)
        f[18], f[19] = math.copysign(min(1.0 / max(r, 1.0), 0.5), cy), min(res, 20.0)
        f[24] = math.hypot(p[-1, 0] - p[0, 0], p[-1, 1] - p[0, 1]) / (path + 1e-6)
    if ok10:
        f[6] = sl[2]
        r10, w10 = rate[-(_K10 - 1):], wi[-(_K10 - 1):]
        sw = float(w10.sum()) + 1e-6
        e10 = r10 - float(w10 @ r10) / sw
        f[7] = math.sqrt(float(w10 @ (e10 * e10)) / sw)
        f[8] = float(np.count_nonzero(r10 > 0.05)) / (_K10 - 1)
        f[9] = float(np.count_nonzero(r10 < -0.05)) / (_K10 - 1)
        s10 = sp[-_K10:]
        m10 = float(s10.sum()) / _K10
        f[13], f[14], f[15] = speed - m10, math.sqrt(max(float(s10 @ s10) / _K10 - m10 * m10, 0.0)), float(s10.min())
        f[17] = (b[-1, 2] - b[-20, 2]) / 9.5
        p = b[-20:, :2]
        cx, cy, r, res, path = _circle(p)
        f[20], f[21] = math.copysign(min(1.0 / max(r, 1.0), 0.5), cy), min(res, 20.0)
        k = min(1.0, 150.0 / r) ** 2      # the centre of a wide circle (a straight leg) fades to nothing
        f[22], f[23] = cx * k, cy * k
        f[25] = math.hypot(p[-1, 0] - p[0, 0], p[-1, 1] - p[0, 1]) / (path + 1e-6)
    return f, om


def _ct(speed, climb, om, lag: float = 0.0) -> np.ndarray:
    """Constant speed, constant turn rate om, constant climb: (8, 3) displacements at HORIZONS in the heading frame.
    om = 0 is constant velocity. Arrays of n tracks give (n, 8, 3). lag: how many seconds old the heading of the
    frame is (it is fitted through the last second, so half a second); the path starts turned on by om * lag."""
    speed, climb, om = (np.asarray(q, float)[..., None] for q in (speed, climb, om))
    om = np.clip(om, -CT_MAX, CT_MAX)
    a, ph = om * HORIZONS, om * lag
    small = np.abs(a) < 1e-4
    a1 = np.where(small, 1.0, a)
    x = np.where(small, 1.0, (np.sin(a1 + ph) - np.sin(ph)) / a1) * speed * HORIZONS
    y = np.where(small, a / 2.0 + ph, (np.cos(ph) - np.cos(a1 + ph)) / a1) * speed * HORIZONS
    return np.stack([x, y, climb * HORIZONS + 0.0 * a], -1)


def _scale(speed: float) -> np.ndarray:
    """(8, 3) metres per unit of net output: errors grow with the horizon and, across the flight path, with speed."""
    return HORIZONS[:, None] * np.array([speed + 1.0, speed + 1.0, 1.0])


def _rot(yaw: float) -> np.ndarray:
    """Rotation heading frame -> world (columns: forward, left, up)."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


# ------------------------------------------------------------------------------------------------- baselines

def cv_predict(history) -> np.ndarray:
    """Constant velocity: (8, 3) world positions at HORIZONS. Velocity = line fit through the last second."""
    tau, d, p0 = _window(history)
    n = len(tau)
    if n < 2:
        return np.repeat(p0[None], len(HORIZONS), 0)
    i1 = max(min(int(np.searchsorted(tau, -1.0 - 1e-6)), n - 3), 0)
    v, _ = _fit(tau[i1:], d[i1:])
    return p0 + HORIZONS[:, None] * v


def turn_rate(trail) -> float:
    """The turn rate of the hand-set console model (the console is a separate application), kept in step with it
    so the comparison is against what the console does today: heading of the last second against the second before."""
    if len(trail) < 3:
        return 0.0
    c = trail[-1]

    def back(dt):
        b = trail[-2]
        for p in reversed(list(trail)[:-1]):
            b = p
            if c[0] - p[0] >= dt:
                break
        return b

    b, a = back(1.0), back(2.0)
    span = (c[0] - a[0]) / 2
    if span < 0.6 or a is b:
        return 0.0
    if math.hypot(b[1] - a[1], b[2] - a[2]) < 0.5 or math.hypot(c[1] - b[1], c[2] - b[2]) < 0.5:
        return 0.0
    d = _wrap(math.atan2(c[2] - b[2], c[1] - b[1]) - math.atan2(b[2] - a[2], b[1] - a[1]))
    return max(-0.8, min(0.8, d / span))


def ctrv_predict(history, ground_z: float | None = None) -> np.ndarray:
    """The hand-set console model: constant speed, constant turn rate, constant climb, stepped at 0.25 s; (8, 3)
    world positions at HORIZONS. Velocity as in cv_predict; a track slower than 0.3 m/s stays where it is."""
    h = np.asarray(history, float).reshape(-1, 4)
    tau, d, p0 = _window(h)
    n = len(tau)
    if n < 2:
        return np.repeat(p0[None], len(HORIZONS), 0)
    i1 = max(min(int(np.searchsorted(tau, -1.0 - 1e-6)), n - 3), 0)
    v, _ = _fit(tau[i1:], d[i1:])
    sp = math.hypot(v[0], v[1])
    if sp < 0.3:
        return np.repeat(p0[None], len(HORIZONS), 0)
    w = turn_rate([tuple(r) for r in h[-(len(tau)):]])
    k = np.arange(1, int(round(HORIZONS[-1] / PATH_STEP_S)) + 1)
    hd = math.atan2(v[1], v[0]) + w * PATH_STEP_S * k
    x = p0[0] + np.cumsum(sp * np.cos(hd)) * PATH_STEP_S
    y = p0[1] + np.cumsum(sp * np.sin(hd)) * PATH_STEP_S
    z = p0[2] + v[2] * PATH_STEP_S * k
    if ground_z is not None:
        z = np.maximum(z, ground_z)
    idx = np.round(HORIZONS / PATH_STEP_S).astype(int) - 1
    return np.stack([x[idx], y[idx], z[idx]], 1)


# ------------------------------------------------------------------------------------------------- forecaster

class Forecaster:
    """The trained forecast. ``Forecaster.load()`` reads the shipped weights; ``predict`` and ``sample_paths`` take
    the track history as a sequence of (t, x, y, z), most recent last."""

    def __init__(self, w: dict):
        self.w = {k: np.asarray(v, float) for k, v in w.items()}
        self.n_nets = int(self.w['n_nets'])
        self.long = bool(self.w.get('long', 0))       # weights from before the long memory have neither entry
        self.ct = bool(self.w.get('base_ct', 0))      # the nets correct a constant-turn path, not a constant-velocity one
        self.n_modes = int(self.w.get('n_modes', 0))  # 0: one answer (the shipped kind); else constant turn + learned heads
        self.r50, self.r90 = self.w['r'][:, 0], self.w['r'][:, 1]
        self._draws = np.random.default_rng(7).standard_normal((256, 25))
        self._pick = np.random.default_rng(11).random(256)      # which mode each of the fixed paths takes
        self._last = (None, None)

    @classmethod
    def load(cls, path=None) -> 'Forecaster':
        with np.load(path or WEIGHTS) as z:
            return cls({k: z[k] for k in z.files})

    def _net(self, name: str, x):
        w = self.w
        h = np.maximum(x @ w[name + '_w0'] + w[name + '_b0'], 0.0)
        h = np.maximum(h @ w[name + '_w1'] + w[name + '_b1'], 0.0)
        return h @ w[name + '_w2'] + w[name + '_b2']

    def _core(self, history):
        """(last point, heading, mean (8, 3) and sigma (8, 3) in the heading frame, velocity now in that frame,
        radii of the 50 % and 90 % regions (8, 2), fallback?, modes (M, 8, 3), their probabilities (M,), their
        spreads (M, 8, 3), number of the mode that is the mean). One-answer weights and the fallback have M = 1."""
        w = self.w
        h = np.asarray(history, float).reshape(-1, 4)
        key = h.tobytes()
        if key == self._last[0]:        # predict and sample_paths on the same track: the work is done once
            return self._last[1]
        out = self._core_new(h)
        self._last = (key, out)
        return out

    def _core_new(self, history):
        w = self.w
        tau, d, p0, i0, ok = _recent(history, self.long)
        if not ok:
            tau, d = tau[i0:], d[i0:]
            v = _fit(tau, d)[0] if len(tau) >= 2 and -tau[0] >= 0.2 else np.zeros(3)
            mean = HORIZONS[:, None] * v
            return p0, 0.0, mean, w['fb_sigma'], v, w['fb_r'], True, mean[None], np.ones(1), w['fb_sigma'][None], 0
        f, yaw, speed, climb, om = _features(tau, d, self.long)
        x = np.clip((f - w['x_mean']) / w['x_sd'], -6.0, 6.0)   # features far outside training cannot run away
        if self.n_modes:
            return self._core_modes(p0, yaw, speed, climb, om, x)
        out = sum(self._net(f'm{i}', x) for i in range(self.n_nets)) / self.n_nets
        sc = _scale(speed)
        v = np.array([speed, 0.0, climb])
        base = _ct(speed, climb, om) if self.ct else HORIZONS[:, None] * v
        mean = base + (out * w['y_sd'] + w['y_mean']).reshape(8, 3) * sc
        ls = np.clip(self._net('s', x) * w['l_sd'] + w['l_mean'], w['l_lo'], w['l_hi'])
        sigma = np.exp(ls).reshape(8, 3) * w['y_sd'].reshape(8, 3) * w['cal'] * sc
        return p0, yaw, mean, sigma, v, w['r'], False, mean[None], np.ones(1), sigma[None], 0

    def _core_modes(self, p0, yaw, speed, climb, om, x):
        """Several futures: mode 0 is the constant-turn path (not learned), modes 1.. are the heads of net 'h'; net 'c'
        says how likely each is to be the one closest to what happens. The mean is the mode with the most
        probability near it (its own plus that of modes that say nearly the same: two heads that agree must not
        lose to a third that stands alone). Its sigma is the spread of the truth around that one answer (net 's');
        the modes' own spreads (net 'q') are narrower: the spread of the truth when that mode was the right one."""
        w, m = self.w, self.n_modes
        sc, ysd = _scale(speed), w['y_sd'].reshape(8, 3)
        v = np.array([speed, 0.0, climb])
        cv = HORIZONS[:, None] * v
        heads = (self._net('h', x).reshape(m - 1, 24) * w['y_sd'] + w['y_mean']).reshape(m - 1, 8, 3) * sc + cv
        modes = np.concatenate([_ct(speed, climb, om, CT_LAG_S)[None], heads])
        lg = self._net('c', x) / float(w['c_temp'])
        p = np.exp(lg - lg.max())
        p /= p.sum()
        z = ((modes - cv) / (sc * ysd)).reshape(m, 24)
        near = np.exp(((z[:, None] - z[None]) ** 2).mean(2) * (-0.5 / float(w['pick_tau']) ** 2))
        top = int(np.argmax(near @ p))
        ls = np.clip(self._net('s', x) * w['l_sd'] + w['l_mean'], w['l_lo'], w['l_hi'])
        sigma = np.exp(ls).reshape(8, 3) * ysd * w['cal'] * sc
        lq = np.clip(self._net('q', x).reshape(m, 24) * w['ql_sd'] + w['ql_mean'], w['ql_lo'], w['ql_hi'])
        msig = np.exp(lq).reshape(m, 8, 3) * ysd * w['qcal'] * sc
        return p0, yaw, modes[top], sigma, v, w['r'], False, modes, p, msig, top

    def predict(self, history, ground_z: float | None = None) -> dict:
        """dict(t (8,), mean (8, 3) world positions, sigma (8, 3) one-sigma along forward / left / up of the present
        heading, cov (8, 3, 3) the same as world covariance, yaw, r50 and r90 (8,), fallback). The 50 % (90 %)
        region at a horizon is the ellipsoid (p - mean)^T cov^-1 (p - mean) <= r50^2 (r90^2). ground_z, if given,
        keeps the mean above the ground.
        Also modes (M, 8, 3) world positions of the M possible futures, mode_p (M,) their probabilities (sum 1),
        mode_sigma (M, 8, 3) the spread around each if it is the right one, mode_top the number of the mode that
        mean is. With the shipped one-answer weights and in the fallback M is 1 and modes[0] is the mean. With
        weights trained with modes, mode 0 is "keeps turning at the present rate" (constant turn), the others are
        learned; mean, sigma, cov, r50, r90 then describe the most likely mode as the one answer."""
        p0, yaw, mean, sigma, _, r, fb, modes, mp, msig, top = self._core(history)
        rot = _rot(yaw)
        world = p0 + mean @ rot.T
        mw = p0 + modes @ rot.T
        if ground_z is not None:
            world[:, 2] = np.maximum(world[:, 2], ground_z)
            mw[..., 2] = np.maximum(mw[..., 2], ground_z)
        cov = np.einsum('ij,hj,kj->hik', rot, sigma ** 2, rot)
        return dict(t=HORIZONS.copy(), mean=world, sigma=sigma.copy(), cov=cov, yaw=yaw, r50=r[:, 0].copy(),
                    r90=r[:, 1].copy(), fallback=fb, modes=mw, mode_p=mp.copy(), mode_sigma=msig.copy(), mode_top=top)

    def mean_path(self, history, ground_z: float | None = None) -> np.ndarray:
        """The expected path on the 0.25 s grid PATH_T, (81, 3) world, starting at the present position; with
        several modes, the path of the most likely one."""
        return self.sample_paths(history, draws=np.zeros((1, 25)), ground_z=ground_z)[0]

    def sample_paths(self, history, n: int = 256, rng=None, draws=None, ground_z: float | None = None) -> np.ndarray:
        """n possible paths, (n, 81, 3) world positions on PATH_T (0 to 20 s every 0.25 s), each starting at the
        present position with the present velocity. A path is a cubic spline through one draw of the positions at
        the horizons; the draws share the error pattern seen in training (a path that is left of the mean at 5 s is
        still left of it at 10 s), so the paths are smooth and their spread at each horizon is the predicted one.
        One more number per path widens or narrows the whole path, because the errors have heavier tails than a
        Gaussian; its size is set in training so the paths' 50 % and 90 % radii match the calibrated regions.
        rng: a numpy Generator; without it the same fixed draws are used on every call, so a likelihood computed
        from the paths does not flicker. draws: (n, 25) standard normal numbers to use instead.
        With several modes each path first takes one of them, as often as that mode is likely (with the fixed draws
        the shares are exact to one path in n), and is then drawn around that mode's path with that mode's spread.
        Paths from draws given by the caller all follow the most likely mode, unless a 26th column holds a number
        from 0 to 1 per path that picks the mode."""
        p0, yaw, _, _, v, _, _, modes, mp, msig, top = self._core(history)
        given = draws is not None
        if not given:
            draws = rng.standard_normal((n, 25)) if rng is not None else (
                self._draws[:n] if n <= len(self._draws) else np.random.default_rng(7).standard_normal((n, 25)))
        draws = np.asarray(draws, float)
        n = len(draws)
        if len(mp) == 1:
            pick = np.zeros(n, int)
        elif given and draws.shape[1] < 26:
            pick = np.full(n, top)
        else:
            if given:
                u = draws[:, 25]
            elif rng is not None:
                u = rng.random(n)
            else:       # evenly spread numbers in a fixed shuffled order: mode shares as exact as n paths allow
                r = self._pick[:n] if n <= len(self._pick) else np.random.default_rng(11).random(n)
                u = (np.argsort(np.argsort(r)) + 0.5) / n
            pick = np.minimum(np.searchsorted(np.cumsum(mp), u, side='right'), len(mp) - 1)
        wide = self.w['tail'][1] * np.exp(self.w['tail'][0] * draws[:, 24:25])
        dev = (wide * (draws[:, :24] @ self.w['chol'].T)).reshape(-1, 8, 3)
        sk = self.w['spline_k']
        centre = np.einsum('gh,mhk->mgk', sk, modes) + self.w['spline_v'][:, None] * v              # (M, 81, 3)
        off = ((msig[pick] * dev).transpose(0, 2, 1).reshape(-1, 8) @ sk.T).reshape(-1, 3, len(sk))      # (n, 3, 81)
        # no path faster than any airframe flies: pull the few that are back toward the path of their mode
        v_c = np.sqrt((np.diff(centre, axis=1) ** 2).sum(2).max(1))[pick] / PATH_STEP_S
        step = off[:, :, 1:] - off[:, :, :-1]
        v_o = np.sqrt((step * step).sum(1).max(1)) / PATH_STEP_S
        off *= (np.maximum(PATH_VMAX - v_c, 1.0) / np.maximum(v_o, 1e-9)).clip(max=1.0)[:, None, None]
        off += centre[pick].transpose(0, 2, 1)
        c, s = math.cos(yaw), math.sin(yaw)
        world = np.empty((len(off), len(sk), 3))
        world[..., 0] = p0[0] + c * off[:, 0] - s * off[:, 1]
        world[..., 1] = p0[1] + s * off[:, 0] + c * off[:, 1]
        world[..., 2] = p0[2] + off[:, 2]
        if ground_z is not None:
            world[..., 2] = np.maximum(world[..., 2], ground_z)
        return world


def inside(pred: dict, k: int, point, level: int = 90) -> bool:
    """Is a world point inside the 50 % or 90 % region of horizon number k of a ``predict`` result?"""
    e = np.asarray(point, float) - pred['mean'][k]
    m2 = float(e @ np.linalg.solve(pred['cov'][k], e))
    return m2 <= float(pred['r50' if level == 50 else 'r90'][k]) ** 2


# ------------------------------------------------------------------------------------------------- training

def _spline_maps():
    """Linear maps from the 8 knot displacements and the start velocity to the path on PATH_T: a cubic spline from
    (0, 0) through the knots, with the given slope at the start and no curvature at the end."""
    from scipy.interpolate import CubicSpline
    kt = np.concatenate([[0.0], HORIZONS])

    def run(y, v0):
        return CubicSpline(kt, np.concatenate([[0.0], y]), bc_type=((1, v0), (2, 0.0)))(PATH_T)

    return np.stack([run(np.eye(8)[i], 0.0) for i in range(8)], 1), run(np.zeros(8), 1.0)


def _table(cases, long: bool = False, ct: bool = False, om: bool = False):
    """Features and normalised targets of the cases that have enough history: (X, Y (n, 24), scale (n, 24)).
    long: with the long-memory features. ct: the target is what is left after a constant-turn path, else after a
    constant-velocity one. om: also return the turn rate of the constant-turn hypothesis, (n,)."""
    xs, ys, ss, oms = [], [], [], []
    for t, p, fut in cases:
        tau, d, p0, _, ok = _recent(np.column_stack([t, p]), long)
        if not ok:
            continue
        f, yaw, speed, climb, w_ct = _features(tau, d, long)
        sc = _scale(speed)
        res = (fut - p0) @ _rot(yaw) - (_ct(speed, climb, w_ct) if ct else HORIZONS[:, None] * np.array([speed, 0.0, climb]))
        xs.append(f)
        ys.append((res / sc).ravel())
        ss.append(sc.ravel())
        oms.append(w_ct)
    return (np.array(xs), np.array(ys), np.array(ss)) + ((np.array(oms),) if om else ())


def train(n_flights: int = 2500, seed: int = 1, n_nets: int = 3, hidden=(96, 64), real: dict | None = None,
          real_passes: int = REAL_PASSES, epochs: int = 12, long: bool = False, ct: bool = False, modes: int = 0,
          log=print) -> dict:
    """Simulate, fit and calibrate; returns the weights dict that ``Forecaster`` takes. real: {name: flying
    stretches} from ``real_flights``; None or {} trains on simulated flights only.
    Three sets of simulated flights with their own seeds: the mean nets learn on the first, the spread net on the
    errors the mean nets make on the second (errors on their own training flights would be too small), and the
    third sets the scale of the spread, the radii of the 50 % / 90 % regions, how the errors at the horizons hang
    together, and the fallback spread.
    Recorded flights join the first set, real_passes passes each (with three flights that is about as many cases
    as the simulated ones). With two or more of them, net i learns without flight i mod (number of flights), so
    for every flight there is a net that has never seen it: its errors on that flight are what a new real flight
    looks like, and they go, next to the simulated ones, into the spread net (first three quarters of the passes)
    and into the calibration (the last quarter). The calibration takes the widest of its groups, see there.
    A fixed number of epochs instead of early stopping: the passes repeat the same moments with new noise, so a
    random validation split would not be independent.
    long: train with the long-memory features (``_long_features``) on histories of up to LONG_S. ct: let the nets
    correct a constant-turn path (turn rate of the last 2.4 s) instead of a constant-velocity one; needs long.
    Both are off in the shipped weights, see the module text.
    modes: 0 (shipped) trains the one-answer model described here; k > 0 trains constant turn plus k learned
    futures instead (``train_modes``, module text "Several futures")."""
    if modes:
        if long or ct:
            raise ValueError('modes goes with the short features and the constant-velocity base only')
        return train_modes(n_flights, seed, modes, hidden, real, real_passes, epochs, log)
    if ct and not long:
        raise ValueError('ct needs long: the turn rate of the constant-turn base comes from the long-memory features')
    from sklearn.neural_network import MLPRegressor
    real = dict(real or {})
    names = sorted(real)
    x, y, _ = _table(simulated_cases(n_flights, seed, long=long), long, ct)
    rt = [_table(real_cases(real[k], real_passes, seed + 4000 + i, long=long), long, ct)[:2] for i, k in enumerate(names)]
    log(f'mean nets: {len(x)} cases from {n_flights} simulated flights' +
        (', ' + ', '.join(f'{len(r[0])} from {k}' for k, r in zip(names, rt)) if names else ', no recorded flights'))
    xa, ya = np.concatenate([x] + [r[0] for r in rt]), np.concatenate([y] + [r[1] for r in rt])
    w = dict(n_nets=np.array(n_nets), long=np.array(int(long)), base_ct=np.array(int(ct)), x_mean=xa.mean(0), x_sd=xa.std(0) + 1e-6, y_mean=ya.mean(0), y_sd=ya.std(0),
             real_flights=np.array(len(names)), real_cases=np.array(sum(len(r[0]) for r in rt)),
             real_seconds=np.array(sum(float(q[0][-1]) for k in names for q in real[k])))

    def norm(x2, y2):
        return np.clip((x2 - w['x_mean']) / w['x_sd'], -6, 6), (y2 - w['y_mean']) / w['y_sd']

    def put(name, net):
        for i, (c, b) in enumerate(zip(net.coefs_, net.intercepts_)):
            w[f'{name}_w{i}'], w[f'{name}_b{i}'] = c, b

    left_out = [i % len(names) if len(names) >= 2 else -1 for i in range(n_nets)]
    for i in range(n_nets):
        use = [r for j, r in enumerate(rt) if j != left_out[i]]
        xn, yn = norm(np.concatenate([x] + [r[0] for r in use]), np.concatenate([y] + [r[1] for r in use]))
        net = MLPRegressor(hidden_layer_sizes=hidden, alpha=1e-4, batch_size=256, learning_rate_init=1e-3, max_iter=epochs,
                           tol=0.0, n_iter_no_change=epochs, random_state=seed + i)
        with warnings.catch_warnings():     # stopping after a fixed number of epochs is meant
            warnings.simplefilter('ignore')
            put(f'm{i}', net.fit(xn, yn))
        log(f'  net {i}: {len(xn)} cases, {net.n_iter_} epochs, loss {net.loss_:.4f}' +
            (f', without {names[left_out[i]]}' if left_out[i] >= 0 else ''))
    w.update(l_mean=np.zeros(24), l_sd=np.ones(24), l_lo=np.full(24, -9.0), l_hi=np.full(24, 9.0), cal=np.ones((8, 3)),
             r=np.ones((8, 2)), fb_sigma=np.ones((8, 3)), fb_r=np.ones((8, 2)), chol=np.eye(24), tail=np.array([0.0, 1.0]))
    w['spline_k'], w['spline_v'] = _spline_maps()
    for k in ('s_w0', 's_w1', 's_w2', 's_b0', 's_b1', 's_b2'):
        w[k] = w['m0' + k[1:]] * 0.0
    fc = Forecaster(w)

    def errors(x2, y2, nets):      # features and the error of the mean of these nets, in net units
        z, yn = norm(x2, y2)
        return z, yn - sum(fc._net(f'm{i}', z) for i in nets) / len(nets)

    # per recorded flight: the errors of the nets that did not learn on it, split by pass into spread and calibration
    zs, es, zc, ec = [], [], [], []
    for j, r in enumerate(rt):
        nets = [i for i in range(n_nets) if left_out[i] == j]
        if nets:
            z, e = errors(r[0], r[1], nets)
            k = 3 * len(z) // 4
            zs.append(z[:k]), es.append(e[:k]), zc.append(z[k:]), ec.append(e[k:])
    z, e = errors(*_table(simulated_cases(n_flights // 2, seed + 1000, long=long), long, ct)[:2], range(n_nets))
    z, e = np.concatenate([z] + zs), np.concatenate([e] + es)
    log(f'spread net: {len(z)} cases, {sum(len(q) for q in zs)} of them from recorded flights')
    lt = np.log(np.abs(e) + 1e-3)
    w['l_mean'], w['l_sd'] = lt.mean(0), lt.std(0)
    w['l_lo'], w['l_hi'] = np.quantile(lt, 0.005, 0), np.quantile(lt, 0.995, 0)
    net = MLPRegressor(hidden_layer_sizes=hidden, alpha=1e-3, batch_size=256, learning_rate_init=1e-3, max_iter=epochs,
                       tol=0.0, n_iter_no_change=epochs, random_state=seed + 50)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        put('s', net.fit(z, (lt - w['l_mean']) / w['l_sd']))
    fc = Forecaster(w)

    z, e = errors(*_table(simulated_cases(n_flights // 4, seed + 2000, long=long), long, ct)[:2], range(n_nets))
    # groups: the simulated set and each recorded flight. One flight is harder to forecast than the next (on the
    # held-out flights a pooled scale left the 50 % region with 36 to 56 % of the truth), so the scale and the radii
    # are those of the group that needs the widest: the regions hold on every group and are wide on the easy ones.
    us = []
    for z, e in [(z, e)] + list(zip(zc, ec)):
        us.append(e / np.exp(np.clip(fc._net('s', z) * w['l_sd'] + w['l_mean'], w['l_lo'], w['l_hi'])))
    w['cal'] = np.max([np.quantile(np.abs(u), 0.6827, 0) for u in us], 0).reshape(8, 3)     # one sigma holds 68 % or more
    us = [u / w['cal'].ravel() for u in us]
    ms = [np.sqrt((u.reshape(-1, 8, 3) ** 2).sum(2)) for u in us]
    w['r'] = np.max([np.stack([np.quantile(m, 0.5, 0), np.quantile(m, 0.9, 0)], 1) for m in ms], 0)
    u = np.concatenate(us)
    w['chol'] = np.linalg.cholesky(np.cov(np.clip(u, -4, 4).T) + 1e-6 * np.eye(24))
    w['tail'] = _tail(w['chol'], w['r'], seed)
    log(f'calibration: {len(u)} cases in {len(us)} groups; path width tail {w["tail"][0]:.2f}, factor {w["tail"][1]:.2f}')
    _fallback(w, n_flights, seed, real, real_passes)
    return w


def _fallback(w: dict, n_flights: int, seed: int, real: dict, real_passes: int) -> None:
    """Spread of the fallback into w: constant velocity from under a second of history; one spread for x and y
    (there is no heading to trust)."""
    names = sorted(real)
    err = []
    short = simulated_cases(n_flights // 4, seed + 3000, short=True)
    for i, k in enumerate(names):       # recorded flights too; nothing is fitted here, so no flight has to be left out
        short += real_cases(real[k], max(real_passes // 4, 1), seed + 5000 + i, short=True)
    for t, p, fut in short:
        tau, d, p0 = _window(np.column_stack([t, p]))
        v = _fit(tau, d)[0] if len(tau) >= 2 and -tau[0] >= 0.2 else np.zeros(3)
        err.append(fut - p0 - HORIZONS[:, None] * v)
    err = np.array(err)
    sxy = np.quantile(np.abs(err[:, :, :2]).reshape(len(err), -1, 2).transpose(0, 2, 1).reshape(-1, 8), 0.6827, 0)
    w['fb_sigma'] = np.stack([sxy, sxy, np.quantile(np.abs(err[:, :, 2]), 0.6827, 0)], 1)
    m = np.sqrt(((err / w['fb_sigma']) ** 2).sum(2))
    w['fb_r'] = np.stack([np.quantile(m, 0.5, 0), np.quantile(m, 0.9, 0)], 1)


# Several futures (off in the shipped weights). Plain numpy: a net with squared error cannot say "one of these".

def _adam(x, grad, sizes, epochs: int, seed: int, bias=None, alpha: float = 1e-4, batch: int = 256, lr: float = 1e-3) -> list:
    """Minibatch Adam on a ReLU net with two hidden layers (what MLPRegressor does, with a loss of our own).
    grad(net output for rows idx, idx, epoch) gives d loss / d output, already divided by the batch size.
    bias: where the output layer starts. Returns [w0, b0, w1, b1, w2, b2]."""
    rng = np.random.default_rng(seed)
    p = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        lim = math.sqrt(6.0 / (a + b))
        p += [rng.uniform(-lim, lim, (a, b)), np.zeros(b)]
    if bias is not None:
        p[5][:] = bias
    m, v, step = [np.zeros_like(q) for q in p], [np.zeros_like(q) for q in p], 0
    for ep in range(epochs):
        order = rng.permutation(len(x))
        for i in range(0, len(x), batch):
            idx = order[i:i + batch]
            a0 = x[idx]
            a1 = np.maximum(a0 @ p[0] + p[1], 0.0)
            a2 = np.maximum(a1 @ p[2] + p[3], 0.0)
            g = grad(a2 @ p[4] + p[5], idx, ep)
            d2 = (g @ p[4].T) * (a2 > 0)
            d1 = (d2 @ p[2].T) * (a1 > 0)
            k = alpha / len(idx)
            gs = [a0.T @ d1 + k * p[0], d1.sum(0), a1.T @ d2 + k * p[2], d2.sum(0), a2.T @ g + k * p[4], g.sum(0)]
            step += 1
            c = lr * math.sqrt(1.0 - 0.999 ** step) / (1.0 - 0.9 ** step)
            for q, mq, vq, gq in zip(p, m, v, gs):
                mq *= 0.9
                mq += 0.1 * gq
                vq *= 0.999
                vq += 0.001 * gq * gq
                q -= c * mq / (np.sqrt(vq) + 1e-8)
    return p


def _run(p: list, x):
    return np.maximum(np.maximum(x @ p[0] + p[1], 0.0) @ p[2] + p[3], 0.0) @ p[4] + p[5]


def _anchors(k: int) -> np.ndarray:
    """Where the k heads start, (k, 24) in target units (correction to constant velocity over _scale): flies on
    straight, turns left and right at 0.3 rad/s, brakes to a stop (3 s time constant); further heads start at
    straight. Only a start: training moves them wherever the flights put them. Starting apart is what matters,
    since heads that start alike stay alike under a winner-takes-all loss."""
    out = np.zeros((k, 8, 3))
    for i, om in ((1, 0.3), (2, -0.3)):
        if i < k:
            a = om * HORIZONS
            out[i, :, 0], out[i, :, 1] = np.sin(a) / a - 1.0, (1.0 - np.cos(a)) / a
    if k > 3:
        out[3, :, 0] = 3.0 * (1.0 - np.exp(-HORIZONS / 3.0)) / HORIZONS - 1.0
    return out.reshape(k, 24)


MODE_SHARE = 0.3       # relaxed winner-takes-all: what the heads that did not win share at the start of training
MODE_ANNEAL = 0.67     # ... falling to nothing over this part of the epochs; after that the winner takes all


def _mode_dist(o, y, c):
    """(heads minus truth (n, k, 24), mean squared distance of every mode from the truth (n, 1 + k), constant turn first)."""
    e = o - y[:, None]
    return e, np.concatenate([((c - y) ** 2).mean(1)[:, None], (e * e).mean(2)], 1)


def train_modes(n_flights: int = 2500, seed: int = 1, k: int = 4, hidden=(96, 64), real: dict | None = None,
                real_passes: int = REAL_PASSES, epochs: int = 12, log=print) -> dict:
    """Weights for a forecaster that gives several futures (1 + k modes: constant turn, k learned heads), on the
    same flights, features and targets as ``train``.
    Heads (net 'h'): one net, k paths out. Per case the mode closest to what happened is the winner (constant turn
    included: where it wins, the heads are left alone); the winning head is pulled to the truth, the others get a
    small share of the pull early on so that none is left without cases (relaxed winner-takes-all, annealed to
    plain winner-takes-all). Classifier (net 'c'): which mode wins, from the same features, cross-entropy; one
    temperature set on flights it has not seen. Spread of the one answer (net 's') and of each mode when it is the
    winner (net 'q'), learned on a second set of flights and scaled on a third, the widest group deciding, as in
    ``train``. One head net trained on everything is shipped; for every recorded flight a second one is trained
    without it (its heads matched to the first by what they predict) to get errors on a real flight the net has
    not seen."""
    from scipy.optimize import linear_sum_assignment
    real = dict(real or {})
    names = sorted(real)
    m = k + 1
    sim = _table(simulated_cases(n_flights, seed), om=True)
    rt = [_table(real_cases(real[n], real_passes, seed + 4000 + i), om=True) for i, n in enumerate(names)]
    log(f'heads: {len(sim[0])} cases from {n_flights} simulated flights' +
        (', ' + ', '.join(f'{len(r[0])} from {n}' for n, r in zip(names, rt)) if names else ', no recorded flights'))
    xa, ya = np.concatenate([sim[0]] + [r[0] for r in rt]), np.concatenate([sim[1]] + [r[1] for r in rt])
    w = dict(n_nets=np.array(0), n_modes=np.array(m), long=np.array(0), base_ct=np.array(0), x_mean=xa.mean(0),
             x_sd=xa.std(0) + 1e-6, y_mean=ya.mean(0), y_sd=ya.std(0), real_flights=np.array(len(names)),
             real_cases=np.array(sum(len(r[0]) for r in rt)),
             real_seconds=np.array(sum(float(q[0][-1]) for n in names for q in real[n])))
    w['spline_k'], w['spline_v'] = _spline_maps()
    sizes = (xa.shape[1],) + tuple(hidden)

    def units(tab):     # features, truth and the constant-turn path in net units
        x, y, s, om = tab
        cv = HORIZONS[None, :, None] * np.stack([x[:, 0], 0.0 * om, x[:, 1]], 1)[:, None]
        c = (_ct(x[:, 0], x[:, 1], om, CT_LAG_S) - cv).reshape(-1, 24) / s
        return np.clip((x - w['x_mean']) / w['x_sd'], -6, 6), (y - w['y_mean']) / w['y_sd'], (c - w['y_mean']) / w['y_sd']

    def fit_heads(tabs, sd):
        x, y, c = (np.concatenate(q) for q in zip(*[units(t) for t in tabs]))

        def grad(out, idx, ep):
            e, d = _mode_dist(out.reshape(-1, k, 24), y[idx], c[idx])
            share = MODE_SHARE * max(0.0, 1.0 - ep / (MODE_ANNEAL * epochs))
            wt = np.full((len(idx), m), share / k)
            wt[np.arange(len(idx)), d.argmin(1)] = 1.0 - share
            return (wt[:, 1:, None] * e * (2.0 / 24.0 / len(idx))).reshape(len(idx), -1)

        return _adam(x, grad, sizes + (k * 24,), epochs, sd, ((_anchors(k) - w['y_mean']) / w['y_sd']).ravel())

    def fit_class(tabs, hp, sd):
        x, y, c = (np.concatenate(q) for q in zip(*[units(t) for t in tabs]))
        d = _mode_dist(_run(hp, x).reshape(-1, k, 24), y, c)[1]
        win = d.argmin(1)

        def grad(out, idx, ep):
            pr = np.exp(out - out.max(1, keepdims=True))
            pr /= pr.sum(1, keepdims=True)
            pr[np.arange(len(idx)), win[idx]] -= 1.0
            return pr / len(idx)

        return _adam(x, grad, sizes + (m,), epochs, sd + 7), win, float(d.min(1).mean())

    hp = fit_heads([sim] + rt, seed)
    cp, win, d_win = fit_class([sim] + rt, hp, seed)
    w['pick_tau'] = np.array(math.sqrt(d_win))      # how far a winner typically is from the truth: modes closer together than that say the same
    log(f'  heads on all {len(xa)} cases: winner off by {d_win:.3f} (net units, squared); shares of the modes as winner ' +
        ' '.join(f'{q:.2f}' for q in np.bincount(win, minlength=m) / len(win)))
    for name, p in (('h', hp), ('c', cp)):
        for i in range(3):
            w[f'{name}_w{i}'], w[f'{name}_b{i}'] = p[2 * i], p[2 * i + 1]

    def look(tab, hp2, cp2):       # per case: features, modes, distances, classifier output
        x, y, c = units(tab)
        o = _run(hp2, x).reshape(-1, k, 24)
        return x, y, np.concatenate([c[:, None], o], 1), _mode_dist(o, y, c)[1], _run(cp2, x)

    # groups of cases the nets have not learned on: simulated sets two and three, and each recorded flight seen by a
    # head net trained without it; first three quarters of its passes for the spread nets, the rest for the scale
    spread = [look(_table(simulated_cases(n_flights // 2, seed + 1000), om=True), hp, cp)]
    cal = [look(_table(simulated_cases(n_flights // 4, seed + 2000), om=True), hp, cp)]
    ref = _run(hp, spread[0][0][:4000]).reshape(-1, k, 24)
    for j in range(len(names) if len(names) >= 2 else 0):
        rest = [sim] + [r for i, r in enumerate(rt) if i != j]
        hj = fit_heads(rest, seed + 1 + j)
        oj = _run(hj, spread[0][0][:4000]).reshape(-1, k, 24)
        order = linear_sum_assignment(((ref[:, :, None] - oj[:, None]) ** 2).mean((0, 3)))[1]      # its head order[i] is our head i
        hj[4] = hj[4].reshape(-1, k, 24)[:, order].reshape(-1, k * 24)
        hj[5] = hj[5].reshape(k, 24)[order].ravel()
        g = look(rt[j], hj, fit_class(rest, hj, seed + 1 + j)[0])
        q = 3 * len(g[0]) // 4
        spread.append(tuple(a[:q] for a in g)), cal.append(tuple(a[q:] for a in g))
        log(f'  heads without {names[j]}: on it the winner is off by {g[3].min(1).mean():.3f}')

    # temperature of the classifier: the one that makes the winners most likely on the spread groups
    lg, wn = np.concatenate([g[4] for g in spread]), np.concatenate([g[3].argmin(1) for g in spread])
    best = (np.inf, 1.0)
    for t in np.arange(0.6, 3.01, 0.1):
        z = lg / t
        z = z - z.max(1, keepdims=True)
        best = min(best, (float(-(z[np.arange(len(z)), wn] - np.log(np.exp(z).sum(1))).mean()), float(t)))
    w['c_temp'] = np.array(best[1])

    def top(g):         # the mode that is given as the one answer, as Forecaster._core_modes picks it
        z = g[4] / best[1]
        p = np.exp(z - z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        near = np.exp(((g[2][:, :, None] - g[2][:, None]) ** 2).mean(3) * (-0.5 / d_win))
        return np.einsum('nij,nj->ni', near, p).argmax(1)

    def err(g):         # error of the one answer, error of the winner, the winner
        r, wn2 = np.arange(len(g[0])), g[3].argmin(1)
        return g[1] - g[2][r, top(g)], g[1] - g[2][r, wn2], wn2

    xs = np.concatenate([g[0] for g in spread])
    et, ew, wn = (np.concatenate(q) for q in zip(*[err(g) for g in spread]))
    log(f'spread nets: {len(xs)} cases, {len(xs) - len(spread[0][0])} of them from recorded flights; classifier temperature {best[1]:.1f}')
    lt = np.log(np.abs(et) + 1e-3)
    w['l_mean'], w['l_sd'] = lt.mean(0), lt.std(0)
    w['l_lo'], w['l_hi'] = np.quantile(lt, 0.005, 0), np.quantile(lt, 0.995, 0)
    tn = (lt - w['l_mean']) / w['l_sd']
    sp = _adam(xs, lambda out, idx, ep: (out - tn[idx]) * (2.0 / 24.0 / len(idx)), sizes + (24,), epochs, seed + 50, alpha=1e-3)
    lw = np.log(np.abs(ew) + 1e-3)
    st = np.zeros((4, m, 24))                   # mean, sd, low and high of log error per mode, over the cases it wins
    st[1] = 1.0
    for i in range(m):
        if (wn == i).sum() >= 50:
            a = lw[wn == i]
            st[:, i] = a.mean(0), a.std(0) + 1e-6, np.quantile(a, 0.005, 0), np.quantile(a, 0.995, 0)
    w['ql_mean'], w['ql_sd'], w['ql_lo'], w['ql_hi'] = st
    qn = (lw - st[0][wn]) / st[1][wn]

    def qgrad(out, idx, ep):                    # each case teaches only the spread of the mode that won it
        g = np.zeros((len(idx), m, 24))
        r = np.arange(len(idx))
        g[r, wn[idx]] = (out.reshape(-1, m, 24)[r, wn[idx]] - qn[idx]) * (2.0 / 24.0 / len(idx))
        return g.reshape(len(idx), -1)

    qp = _adam(xs, qgrad, sizes + (m * 24,), epochs, seed + 51, alpha=1e-3)
    for name, p in (('s', sp), ('q', qp)):
        for i in range(3):
            w[f'{name}_w{i}'], w[f'{name}_b{i}'] = p[2 * i], p[2 * i + 1]

    # scale: per group, the widest decides (see train)
    us, uq = [], []
    for g in cal:
        et, ew, wn = err(g)
        us.append(et / np.exp(np.clip(_run(sp, g[0]) * w['l_sd'] + w['l_mean'], w['l_lo'], w['l_hi'])))
        lq = np.clip(_run(qp, g[0]).reshape(-1, m, 24)[np.arange(len(wn)), wn] * st[1][wn] + st[0][wn], st[2][wn], st[3][wn])
        uq.append((ew / np.exp(lq), wn))
    w['cal'] = np.max([np.quantile(np.abs(u), 0.6827, 0) for u in us], 0).reshape(8, 3)
    ms = [np.sqrt(((u / w['cal'].ravel()).reshape(-1, 8, 3) ** 2).sum(2)) for u in us]
    w['r'] = np.max([np.stack([np.quantile(q, 0.5, 0), np.quantile(q, 0.9, 0)], 1) for q in ms], 0)
    qcal = np.ones((m, 24))
    for i in range(m):
        qs = [np.quantile(np.abs(u[wn == i]), 0.6827, 0) for u, wn in uq if (wn == i).sum() >= 100]
        if qs:
            qcal[i] = np.max(qs, 0)
    w['qcal'] = qcal.reshape(m, 8, 3)
    uq = [u / qcal[wn] for u, wn in uq]
    ms = [np.sqrt((u.reshape(-1, 8, 3) ** 2).sum(2)) for u in uq]
    rq = np.max([np.stack([np.quantile(q, 0.5, 0), np.quantile(q, 0.9, 0)], 1) for q in ms], 0)
    w['chol'] = np.linalg.cholesky(np.cov(np.clip(np.concatenate(uq), -4, 4).T) + 1e-6 * np.eye(24))
    w['tail'] = _tail(w['chol'], rq, seed)
    log(f'calibration: {sum(len(u) for u in us)} cases in {len(us)} groups; path width tail {w["tail"][0]:.2f}, factor {w["tail"][1]:.2f}')
    w.update(fb_sigma=np.ones((8, 3)), fb_r=np.ones((8, 2)))
    _fallback(w, n_flights, seed, real, real_passes)
    return w


def _tail(chol, r, seed: int) -> np.ndarray:
    """Width of the sampled paths: exp(a * normal) * b per path, a and b chosen so their 50 % and 90 % radii match r."""
    g = np.random.default_rng(seed).standard_normal((20000, 25))
    base = np.sqrt(((g[:, :24] @ chol.T).reshape(-1, 8, 3) ** 2).sum(2))
    best = (np.inf, 0.0, 1.0)
    for a in np.arange(0.0, 1.01, 0.05):
        q = np.quantile(base * np.exp(a * g[:, 24:]), [0.5, 0.9], 0).T
        b = float(np.exp(np.mean(np.log(r / q))))
        best = min(best, (float(((np.log(r / (b * q))) ** 2).sum()), float(a), b))
    return np.array(best[1:])


def save(w: dict, path=None) -> Path:
    path = Path(path or WEIGHTS)
    np.savez_compressed(path, **{k: np.asarray(v, np.float32) for k, v in w.items()})
    return path


# ------------------------------------------------------------------------------------------------- evaluation

def evaluate(cases, fc: Forecaster, ground_z: float | None = None, min_history_s: float = MIN_HISTORY_S) -> dict:
    """Per horizon: count, mean and 90th percentile of the 3D position error for constant velocity ('cv'), the
    hand-set constant turn model ('ctrv') and the forecaster ('model'), and how often the truth is inside the
    forecaster's 50 % and 90 % regions. Cases with less history than min_history_s are left out.
    'model' is the one answer (the most likely mode). With several modes also 'best', the mode that came closest
    over the whole path (error over horizon, squared, summed: what the set of modes is worth), and 'exp', the
    error to expect when a mode is drawn by its probability (a model cannot look good here by gambling); with one
    mode both equal 'model'."""
    err = {k: [] for k in ('cv', 'ctrv', 'model', 'best', 'exp')}
    in50, in90 = [], []
    for t, p, fut in cases:
        if t[-1] - t[0] < min_history_s - 1e-6 or len(t) < 4:
            continue
        h = np.column_stack([t, p])
        pr = fc.predict(h, ground_z=ground_z)
        cv = cv_predict(h)
        if ground_z is not None:
            cv[:, 2] = np.maximum(cv[:, 2], ground_z)
        e = fut - pr['mean']
        err['cv'].append(np.linalg.norm(fut - cv, axis=1))
        err['ctrv'].append(np.linalg.norm(fut - ctrv_predict(h, ground_z), axis=1))
        err['model'].append(np.linalg.norm(e, axis=1))
        em = np.linalg.norm(fut - pr['modes'], axis=2)
        err['best'].append(em[int(np.argmin(np.nansum((em / HORIZONS) ** 2, 1)))])
        err['exp'].append(pr['mode_p'] @ em)
        m = np.sqrt(((e @ _rot(pr['yaw'])) ** 2 / pr['sigma'] ** 2).sum(1))
        in50.append(np.where(np.isnan(m), np.nan, m <= pr['r50']))
        in90.append(np.where(np.isnan(m), np.nan, m <= pr['r90']))
    out = dict(n=np.sum(~np.isnan(np.array(err['model'])), 0))
    with warnings.catch_warnings():     # horizons past the end of a short flight are all NaN
        warnings.simplefilter('ignore', RuntimeWarning)
        for k, v in err.items():
            v = np.array(v)
            out[k + '_mean'], out[k + '_p90'] = np.nanmean(v, 0), np.nanquantile(v, 0.9, 0)
        out['in50'], out['in90'] = np.nanmean(np.array(in50), 0), np.nanmean(np.array(in90), 0)
    return out


def format_table(res: dict, title: str) -> str:
    """The evaluation as text: one row per horizon that has data."""
    rows = [title, '  horizon     n |  const. velocity |  const. turn    |  forecaster     | inside 50 %  90 %',
            '                |   mean     p90   |   mean     p90  |   mean     p90  |']
    for k, h in enumerate(HORIZONS):
        if res['n'][k] == 0:
            continue
        rows.append(f'  {h:5.0f} s {res["n"][k]:5d} | {res["cv_mean"][k]:6.2f}  {res["cv_p90"][k]:6.2f}   |'
                    f' {res["ctrv_mean"][k]:6.2f}  {res["ctrv_p90"][k]:6.2f}  |'
                    f' {res["model_mean"][k]:6.2f}  {res["model_p90"][k]:6.2f}  |'
                    f'      {100 * res["in50"][k]:4.0f}  {100 * res["in90"][k]:4.0f}')
    return '\n'.join(rows)
