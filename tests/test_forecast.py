import math

import numpy as np

from dronetrack import forecast as F
from dronetrack.forecast import Forecaster, HORIZONS, PATH_T

FC = Forecaster.load()


def straight(speed=8.0, heading=0.3, climb=0.0, seconds=3.0, start=(40.0, -20.0, 30.0)):
    t = np.arange(0, seconds + 1e-9, 0.1)
    return np.column_stack([t, start[0] + speed * math.cos(heading) * t, start[1] + speed * math.sin(heading) * t,
                            start[2] + climb * t])


def circle(speed=8.0, radius=25.0, seconds=3.0, left=True):
    t = np.arange(0, seconds + 1e-9, 0.1)
    a = speed / radius * t * (1 if left else -1)
    return np.column_stack([t, radius * np.sin(a), radius * (1 - np.cos(a)) * (1 if left else -1), np.full(len(t), 30.0)])


def test_shapes_and_types():
    h = straight()
    p = FC.predict([tuple(r) for r in h])        # a plain list of tuples works as well as an array
    assert np.allclose(p['t'], HORIZONS) and p['mean'].shape == (8, 3) and p['sigma'].shape == (8, 3)
    assert p['cov'].shape == (8, 3, 3) and p['r50'].shape == (8,) and not p['fallback']
    assert np.all(p['sigma'] > 0) and np.all(np.diff(p['sigma'][:, 0]) > 0)     # less sure further ahead
    assert np.all(np.linalg.eigvalsh(p['cov']) > 0) and np.all(p['r90'] > p['r50'])
    paths = FC.sample_paths(h, 64)
    assert paths.shape == (64, len(PATH_T), 3) and np.isfinite(paths).all()


def test_rotation_and_translation_do_not_matter():
    h = circle()
    h[:, 1:] += np.random.default_rng(0).normal(0, 0.3, (len(h), 3))
    a, shift = 1.1, np.array([300.0, -120.0, 15.0])
    rot = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    g = np.column_stack([h[:, 0] + 50.0, h[:, 1:] @ rot.T + shift])
    p, q = FC.predict(h), FC.predict(g)
    assert np.allclose(p['mean'] @ rot.T + shift, q['mean'], atol=1e-6)
    assert np.allclose(p['sigma'], q['sigma'], atol=1e-6)
    assert np.allclose(rot @ p['cov'] @ rot.T, q['cov'], atol=1e-6)
    assert np.allclose(FC.sample_paths(h, 16) @ rot.T + shift, FC.sample_paths(g, 16), atol=1e-6)


def test_straight_flight_is_predicted_straight():
    h = straight(speed=8.0, heading=0.3)
    p = FC.predict(h)
    d = (p['mean'] - h[-1, 1:]) @ F._rot(0.3)       # forward / left / up of the flight direction
    for k in range(4):                              # up to 5 s: close to where constant speed puts it, not off to a side
        assert abs(d[k, 0] - 8.0 * HORIZONS[k]) < 0.25 * 8.0 * HORIZONS[k]
        assert abs(d[k, 1]) < 0.1 * 8.0 * HORIZONS[k] and abs(d[k, 2]) < 0.1 * 8.0 * HORIZONS[k]


def test_steady_turn_is_predicted_as_a_turn():
    for left in (True, False):
        h = circle(speed=8.0, radius=25.0, left=left)
        hd = 8.0 / 25.0 * 3.0 * (1 if left else -1)
        d = (FC.predict(h)['mean'] - h[-1, 1:]) @ F._rot(hd)
        side = d[:, 1] * (1 if left else -1)
        assert side[1] > 0.5 and side[2] > 1.5 and side[3] > 3.0      # bends to the inside of the turn
        truth = circle(speed=8.0, radius=25.0, seconds=6.0, left=left)[-1, 1:]      # 3 s further round the circle
        assert np.linalg.norm(FC.predict(h)['mean'][2] - truth) < np.linalg.norm(F.cv_predict(h)[2] - truth)


def test_short_history_falls_back_to_constant_velocity():
    h = straight(speed=6.0, heading=-1.0, climb=1.0, seconds=0.5)
    p = FC.predict(h)
    v = np.array([6.0 * math.cos(-1.0), 6.0 * math.sin(-1.0), 1.0])
    assert p['fallback'] and np.allclose(p['mean'], h[-1, 1:] + HORIZONS[:, None] * v, atol=1e-6)
    full = FC.predict(straight(speed=6.0, heading=-1.0, climb=1.0))
    assert np.all(p['sigma'][:, :2] > full['sigma'][:, :2])          # and it says it knows less
    one = FC.predict([(0.0, 1.0, 2.0, 3.0)])
    assert one['fallback'] and np.allclose(one['mean'], [1.0, 2.0, 3.0])
    assert FC.sample_paths([(0.0, 1.0, 2.0, 3.0)], 8).shape == (8, len(PATH_T), 3)


def test_sample_paths_start_here_and_follow_the_forecast():
    h = circle()
    paths = FC.sample_paths(h, 256, rng=np.random.default_rng(1))
    assert np.allclose(paths[:, 0], h[-1, 1:])
    step = np.linalg.norm(np.diff(paths, axis=1), axis=2) / F.PATH_STEP_S
    assert np.median(step[:, 0]) < 12.0 and step.max() <= F.PATH_VMAX + 1e-6      # starts at the present 8 m/s, never faster than an airframe
    p = FC.predict(h)
    idx = np.round(HORIZONS / F.PATH_STEP_S).astype(int)
    assert np.allclose(FC.mean_path(h)[idx], p['mean'], atol=1e-6)   # the mean path passes through the forecast
    for k in (2, 5):                                                 # the cloud of paths is centred on it, with its spread
        e = (paths[:, idx[k]] - p['mean'][k]) @ F._rot(p['yaw'])
        assert np.all(np.abs(np.median(e, 0)) < 0.5 * p['sigma'][k])
        s = np.percentile(np.abs(e), 68.27, 0) / p['sigma'][k]
        assert np.all(s > 0.5) and np.all(s < 2.0)
    assert np.array_equal(FC.sample_paths(h, 32), FC.sample_paths(h, 32))      # no rng: the same paths every call
    assert FC.sample_paths(h, 8, ground_z=29.0)[..., 2].min() >= 29.0


def test_irregular_history_with_a_gap():
    h = straight()
    keep = np.ones(len(h), bool)
    keep[8:17] = False
    keep[[3, 21, 26]] = False
    p, q = FC.predict(h[keep]), FC.predict(h)
    assert not p['fallback'] and np.linalg.norm(p['mean'][2] - q['mean'][2]) < 3.0


def test_simulator_respects_its_limits():
    rng = np.random.default_rng(3)
    for _ in range(20):
        tr = F.simulate_flight(rng)
        v = np.diff(tr, axis=0) / F.DT
        assert np.hypot(v[:, 0], v[:, 1]).max() < F.MR_FAST_VMAX[1] + 8.0      # top speed plus a gust
        assert np.abs(v[:, 2]).max() < 12.0 and tr[:, 2].min() >= 0.5
        t, obs = F.observe(tr, rng)
        assert len(t) == len(obs) and np.all(np.diff(t) > 0)


def test_shipped_weights_were_trained_with_recorded_flights():
    assert int(FC.w['real_flights']) >= 3 and int(FC.w['real_cases']) > 10000 and float(FC.w['real_seconds']) > 600.0


def test_recorded_flight_is_cleaned_and_cut_into_cases(tmp_path):
    t = np.arange(0, 120.0, 0.2)
    ang = 0.1 * np.cumsum(np.minimum(1.0, np.minimum(t, t[-1] - t) / 3.0)) * 0.2      # speeds up and brakes over 3 s
    fly = np.column_stack([60.0 * np.cos(ang), 60.0 * np.sin(ang), 20.0 + 0.05 * t])      # 6 m/s on a 60 m circle
    p = np.concatenate([np.repeat(fly[:1], 100, 0), fly, np.repeat(fly[-1:], 100, 0)])      # 20 s on the spot at either end
    p[350] += (1.5, -1.0, 0.5)                                                       # one GPS jump
    idx = np.delete(np.arange(len(p)), [400, 401, 500, 501, 502, 503, 504, 505, 506, 507])      # a short and a long hole
    f = tmp_path / 'x_rtk.txt'
    np.savetxt(f, np.column_stack([idx, p[idx]]), header='comment line')
    parts, info = F.load_rtk(f)
    assert info['glitches'] == 1 and info['gaps'] == 1 and len(parts) == 2
    assert abs(info['kept_seconds'] - (120.0 + 2 * F.REAL_STILL_KEEP_S - 1.6)) < 3.0      # the waiting is gone but for 3 s each end
    for tt, q in parts:
        assert np.linalg.norm(np.diff(q, axis=0), axis=1).max() < 6.0 * 0.2 * 3 + 0.1      # nothing left that jumps
    assert set(F.real_flights(tmp_path)) == {'x_rtk'} and F.real_flights(tmp_path / 'none') == {}
    cases = F.real_cases(parts, 2, seed=5)
    again = F.real_cases(parts, 2, seed=5)
    assert len(cases) > 100 and all(np.array_equal(a[1], b[1]) for a, b in zip(cases, again))      # fixed seed, same cases
    x, y, _ = F._table(cases)
    assert x.shape[1] == len(FC.w['x_mean']) and y.shape[1] == 24 and np.isfinite(x).all() and np.isfinite(y).all()
    plain = F.real_cases(parts, 1, seed=5, augment=False)
    r = np.array([np.hypot(*(c[2][-1, :2])) for c in plain])                        # as flown: every future point on the circle
    assert np.all(np.abs(r - 60.0) < 0.5)


def orbit(speed=8.0, radius=25.0, seconds=12.0, left=True):
    """A circle flown from the origin heading +x, to the left or (mirrored) to the right; heading at the end is
    speed / radius * seconds, negative to the right."""
    t = np.arange(0, seconds + 1e-9, 0.1)
    a = speed / radius * t
    return np.column_stack([t, radius * np.sin(a), radius * (1 - np.cos(a)) * (1 if left else -1), np.full(len(t), 30.0)])


def test_history_longer_than_the_model_reads_changes_nothing():
    h = circle(seconds=40.0)
    assert np.allclose(FC.predict(h)['mean'], FC.predict(h[-(int(F.LONG_S / 0.1) + 1):])['mean'], atol=1e-9)
    assert FC.predict(h)['sigma'] is not FC.predict(h)['sigma']        # the caller's copy, not the one kept for the next call


def test_long_memory_features():
    def long_part(h):
        tau, d, p0, i0, ok = F._recent(h, True)
        f, yaw, speed, climb, om = F._features(tau, d, True)
        assert ok and np.isfinite(f).all() and len(f) == len(F._features(tau[i0:], d[i0:])[0]) + F.N_LONG
        return f[-F.N_LONG:], om

    f, om = long_part(orbit(seconds=12.0))          # a steady left orbit, 0.32 rad/s
    assert np.all(f[1:4] == 1.0) and np.allclose(f[4:7], 0.32, atol=0.01) and abs(om - 0.32) < 0.01
    assert f[7] < 0.02 and f[8] == 1.0 and f[9] == 0.0 and f[10] >= 9.0 and f[11] == 0.0      # one way all the time
    assert abs(f[20] - 1 / 25.0) < 1e-3 and f[21] < 0.05 and np.hypot(f[22], f[23] - 25.0) < 6.0      # the circle and its centre
    assert f[25] < 0.8
    g, _ = long_part(orbit(seconds=12.0, left=False))
    assert np.allclose(g[4:7], -0.32, atol=0.01) and g[9] == 1.0 and g[20] < 0 and g[23] < 0
    f, om = long_part(straight(speed=6.0, climb=0.5, seconds=12.0))
    assert abs(om) < 1e-9 and np.allclose(f[4:10], 0.0, atol=1e-6) and f[10] == 0.0 and f[11] >= 9.0
    assert abs(f[20]) < 1e-3 and np.allclose(f[22:24], 0.0, atol=1e-3) and np.allclose(f[24:26], 1.0, atol=1e-6)
    assert np.allclose(f[16:18], 0.5, atol=1e-6) and np.allclose(f[12:14], 0.0, atol=1e-6)
    f, om = long_part(straight(seconds=7.0))                                  # 7 s of track: the 10 s groups stay empty
    assert f[2] == 1.0 and f[3] == 0.0 and np.all(f[[6, 7, 8, 9, 13, 14, 15, 17, 20, 21, 22, 23, 25]] == 0.0)
    f, om = long_part(circle(seconds=2.0))                                    # a young track: nothing but its age
    assert om == 0.0 and f[0] == 2.0 and np.all(f[1:] == 0.0)
    noisy = orbit(seconds=12.0)
    noisy[:, 1:] += np.random.default_rng(2).normal(0, 0.5, (len(noisy), 3))
    noisy = noisy[np.random.default_rng(3).random(len(noisy)) > 0.2]         # and a fifth of the points missing
    f, om = long_part(noisy)
    assert abs(f[6] - 0.32) < 0.05 and abs(f[20] - 1 / 25.0) < 0.01 and f[10] >= 6.0


def test_young_track_works_whatever_the_model_reads():
    for seconds in (1.0, 2.0, 2.4, 3.0):
        h = circle(seconds=seconds)
        p = FC.predict(h)
        assert not p['fallback'] and np.isfinite(p['mean']).all() and np.isfinite(p['sigma']).all() and np.all(p['sigma'] > 0)
        assert np.isfinite(FC.sample_paths(h, 16)).all()
        assert np.array_equal(p['mean'], FC.predict([tuple(r) for r in h])['mean'])      # nothing depends on an earlier call


def test_steady_orbit_of_12_s_is_forecast_round_the_circle():
    # 8 m/s on a 25 m circle for 12 s. What "keeps orbiting" can mean for a mean forecast: the expected position
    # averages over going on round and leaving the circle, so it falls inside the circle. At 5 s it has to be
    # within half the distance flown of the true place on the circle, at 10 s within the circle's diameter plus a
    # little (the shipped weights sit right at the diameter: they do not hold an orbit that long), both far
    # better than flying straight on, and on the inside of the turn.
    for left in (True, False):
        h = orbit(seconds=12.0, left=left)
        full = orbit(seconds=22.0, left=left)
        mean, cv = FC.predict(h)['mean'], F.cv_predict(h)
        for k, limit in ((3, 20.0), (5, 55.0)):
            truth = full[int(round((12.0 + HORIZONS[k]) * 10)), 1:]
            err = np.linalg.norm(mean[k] - truth)
            assert err < limit and err < 0.55 * np.linalg.norm(cv[k] - truth)
        hd = 8.0 / 25.0 * 12.0 * (1 if left else -1)
        side = ((mean - h[-1, 1:]) @ F._rot(hd))[:, 1] * (1 if left else -1)
        assert side[3] > 3.0 and side[5] > 8.0


def test_straight_leg_of_12_s_is_forecast_straight_and_not_shortened():
    # the guard against a model that has learned its training field and turns every drone back: at 6 m/s constant
    # speed is 60 m after 10 s, the simulation-only model says 46 m, one trained 40 times over the recorded flights 30 m
    for speed, least in ((6.0, 41.0), (12.0, 86.0)):
        d = {}
        for seconds in (3.0, 12.0):
            h = straight(speed=speed, heading=0.0, seconds=seconds)
            d[seconds] = FC.predict(h)['mean'][5] - h[-1, 1:]
            assert d[seconds][0] >= least and abs(d[seconds][1]) < 0.1 * speed * 10.0 and abs(d[seconds][2]) < 3.0
        assert d[12.0][0] >= 0.95 * d[3.0][0]       # knowing that it has flown straight for longer must not shorten it


# ---- several futures (Forecaster keys modes, mode_p, mode_sigma, mode_top; weights from train(modes=k))

def test_shipped_weights_give_one_mode_that_is_the_mean():
    for h in (circle(), straight(seconds=0.5)):                 # the trained answer and the fallback
        p = FC.predict(h)
        assert p['modes'].shape == (1, 8, 3) and np.array_equal(p['modes'][0], p['mean']) and p['mode_top'] == 0
        assert np.array_equal(p['mode_p'], [1.0]) and np.array_equal(p['mode_sigma'][0], p['sigma'])
    assert FC.predict(circle(), ground_z=31.0)['modes'][..., 2].min() >= 31.0


_MODES = []


def modes_fc():
    """A small model with three learned futures next to constant turn, trained here in a few seconds on simulated
    flights only: enough to check the mechanics, far too little to check how good it is."""
    if not _MODES:
        _MODES.append(Forecaster(F.train(n_flights=80, seed=3, modes=3, epochs=3, log=lambda s: None)))
    return _MODES[0]


def test_modes_have_the_right_shapes_and_probabilities_sum_to_one():
    fc = modes_fc()
    rng = np.random.default_rng(4)
    for h in (straight(), circle(), circle(left=False, seconds=1.5), orbit()):
        h = h.copy()
        h[:, 1:] += rng.normal(0, 0.3, (len(h), 3))
        p = fc.predict(h)
        assert p['modes'].shape == (4, 8, 3) and p['mode_p'].shape == (4,) and p['mode_sigma'].shape == (4, 8, 3)
        assert np.all(p['mode_p'] >= 0) and abs(p['mode_p'].sum() - 1.0) < 1e-9 and np.all(p['mode_sigma'] > 0)
        assert np.isfinite(p['modes']).all() and 0 <= p['mode_top'] < 4 and not p['fallback']
        assert np.array_equal(p['mean'], p['modes'][p['mode_top']])            # the one answer is one of the futures
        assert p['mean'].shape == (8, 3) and p['sigma'].shape == (8, 3) and p['cov'].shape == (8, 3, 3)
        assert np.all(np.linalg.eigvalsh(p['cov']) > 0) and np.all(p['r90'] > p['r50'])
        idx = np.round(HORIZONS / F.PATH_STEP_S).astype(int)
        assert np.allclose(fc.mean_path(h)[idx], p['mean'], atol=1e-6)         # and the mean path runs through it
        assert fc.predict(h, ground_z=29.5)['modes'][..., 2].min() >= 29.5
    short = fc.predict(straight(seconds=0.5))                                  # the fallback stays one mode
    assert short['fallback'] and short['modes'].shape == (1, 8, 3) and np.array_equal(short['mode_p'], [1.0])


def test_mode_zero_keeps_turning_and_modes_turn_with_the_world():
    fc = modes_fc()
    for speed, radius in ((8.0, 25.0), (12.0, 60.0)):
        for left in (True, False):
            h, full = orbit(speed, radius, 12.0, left), orbit(speed, radius, 22.0, left)
            m0 = fc.predict(h)['modes'][0]
            for k in (3, 5):                                                    # 5 and 10 s on: still on the circle
                assert np.linalg.norm(m0[k] - full[int(round((12.0 + HORIZONS[k]) * 10)), 1:]) < 1.5
    h = straight(speed=7.0, heading=0.0, climb=0.5)
    assert np.allclose(fc.predict(h)['modes'][0] - h[-1, 1:], HORIZONS[:, None] * [7.0, 0.0, 0.5], atol=1e-6)
    h = circle()
    h[:, 1:] += np.random.default_rng(0).normal(0, 0.3, (len(h), 3))
    a, shift = 1.1, np.array([300.0, -120.0, 15.0])
    rot = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    g = np.column_stack([h[:, 0] + 50.0, h[:, 1:] @ rot.T + shift])
    p, q = fc.predict(h), fc.predict(g)
    assert np.allclose(p['modes'] @ rot.T + shift, q['modes'], atol=1e-6) and np.allclose(p['mode_p'], q['mode_p'], atol=1e-9)
    assert np.allclose(fc.sample_paths(h, 64) @ rot.T + shift, fc.sample_paths(g, 64), atol=1e-6)


def test_sampled_paths_take_the_modes_as_often_as_they_are_likely():
    fc = modes_fc()
    thin = Forecaster({**fc.w, 'qcal': fc.w['qcal'] * 1e-9})                   # no spread: every path lies on its mode
    h = circle()
    h[:, 1:] += np.random.default_rng(1).normal(0, 0.3, (len(h), 3))
    p = thin.predict(h)
    assert np.array_equal(p['mode_p'], fc.predict(h)['mode_p']) and p['mode_p'].max() < 0.95      # more than one future in play
    idx = np.round(HORIZONS / F.PATH_STEP_S).astype(int)

    def shares(paths):
        d = np.linalg.norm(paths[:, None, idx] - p['modes'][None], axis=3).max(2)                # (paths, modes)
        assert np.all(d.min(1) < 1e-4)
        return np.bincount(d.argmin(1), minlength=4) / len(paths)

    assert np.abs(shares(thin.sample_paths(h, 256)) - p['mode_p']).max() <= 1.0 / 256 + 1e-9      # fixed draws: exact to a path
    assert np.abs(shares(thin.sample_paths(h, 100)) - p['mode_p']).max() <= 1.0 / 100 + 1e-9
    assert np.abs(shares(thin.sample_paths(h, 4000, rng=np.random.default_rng(2))) - p['mode_p']).max() < 0.03
    assert shares(thin.sample_paths(h, draws=np.zeros((5, 25))))[p['mode_top']] == 1.0            # the caller's draws: the most likely mode
    u = np.column_stack([np.zeros((400, 25)), (np.arange(400) + 0.5) / 400])
    assert np.abs(shares(thin.sample_paths(h, draws=u)) - p['mode_p']).max() <= 1.0 / 400 + 1e-9  # a 26th column picks the mode
    paths = fc.sample_paths(h, 256)                                            # with the spread: smooth, from here, the same every call
    assert np.allclose(paths[:, 0], h[-1, 1:]) and np.array_equal(paths, fc.sample_paths(h, 256))
    assert (np.linalg.norm(np.diff(paths, axis=1), axis=2) / F.PATH_STEP_S).max() <= F.PATH_VMAX + 1e-6


def test_modes_training_is_repeatable_and_survives_saving(tmp_path):
    a = F.train(n_flights=24, seed=5, modes=2, epochs=1, log=lambda s: None)
    b = F.train(n_flights=24, seed=5, modes=2, epochs=1, log=lambda s: None)
    assert a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)
    fc = Forecaster.load(F.save(a, tmp_path / 'm.npz'))
    assert fc.n_modes == 3 and FC.n_modes == 0
    h = circle()
    assert np.allclose(fc.predict(h)['modes'], Forecaster(a).predict(h)['modes'], atol=0.05)
    assert np.allclose(fc.predict(h)['mode_p'], Forecaster(a).predict(h)['mode_p'], atol=1e-3)
