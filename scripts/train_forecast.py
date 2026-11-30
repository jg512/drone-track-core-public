"""Train the path forecaster (dronetrack/forecast.py) on simulated and recorded flights and print how it does.

    .venv/bin/python scripts/train_forecast.py                 # train, write dronetrack/models/forecast.npz, evaluate
    .venv/bin/python scripts/train_forecast.py --eval          # evaluate the shipped weights only
    .venv/bin/python scripts/train_forecast.py --old OLD.npz   # either of the two, with an earlier model next to it
    .venv/bin/python scripts/train_forecast.py --long          # train with the long-memory features (not what is shipped)
    .venv/bin/python scripts/train_forecast.py --modes 4 --out FILE.npz   # several futures (not what is shipped)
    .venv/bin/python scripts/train_forecast.py --eval --out FILE.npz      # evaluate those weights, not the shipped ones

Fixed seeds, one thread: the same run gives the same weights. Takes several minutes on one core.
Recorded flights for training are read from examples/eth_tracks (ETH datasets 1, 3 and 4); without that folder
the training uses simulated flights only and says so.
The other real flight (ETH dataset 2: examples/eth_clip, and examples/eth_long which contains it) is only read in
the evaluation at the end. It is the one real check there is: do not use it to train or to choose a setting.
--long trains with the long-memory features (forecast.py, "Long memory"); the cases then carry up to 15 s of track.
Weights without them read the last 3 s of it, so the two kinds can be compared on the same cases.
--modes K trains constant turn plus K learned futures (forecast.py, "Several futures"). It has to be given --out, so
the shipped weights are not overwritten by a model that was tried and not adopted. For such weights the "forecaster"
columns are the most likely mode, "best" is the mode that came closest and "exp" the error to expect when a mode is
drawn by its probability.
The straight-flight probe at the end is a guard, not a score: recorded flights that all stay in one field teach a
model to turn every drone back, and the probe shows it (a drone flying straight at 6 m/s is 60 m on after 10 s;
the simulation-only model says 46 m, a model that has learned the field says 30 m).
"""
import os
import sys
import time
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dronetrack import forecast as F  # noqa: E402

TRAIN_SEED, TEST_SEED = 1, 777    # train() also uses TRAIN_SEED + 1000, + 2000, + 3000 for its other sets
REAL_NOISE_M = (0.3, 1.0)         # white noise per axis added to the RTK positions: a good and a poor tracker


def straight(speed: float, seconds: float) -> np.ndarray:
    t = np.arange(0.0, seconds + 1e-9, 0.1)
    return np.column_stack([t, speed * t, 0.0 * t, 30.0 + 0.0 * t])


def probe(fc) -> str:
    """How far ahead the forecast puts a drone after 10 s that has flown dead straight for 3 s and for 12 s."""
    return ', '.join(f'{sp} m/s for {sec} s: {fc.predict(straight(sp, sec))["mean"][5, 0] - sp * sec:.1f} m'
                     for sp in (6, 12) for sec in (3, 12))


def bench(fc, cases=None) -> tuple[float, float, float]:
    """Milliseconds per predict, per sample_paths(256), and per predict followed by sample_paths(256) on the same
    track (what the console does; the features and the nets are then worked out once). History as a list of
    tuples; without cases, 200 moments of simulated flights with a full 15 s of track at 10 Hz."""
    if cases is None:
        rng = np.random.default_rng(5)
        hs = []
        for _ in range(20):
            tr = F.simulate_flight(rng)
            tr = tr + 0.3 * rng.standard_normal(tr.shape)
            for k in range(160, 460, 30):
                hs.append([(i * F.DT, *tr[i]) for i in range(k - 150, k + 1)])
    else:
        hs = [[tuple(r) for r in np.column_stack([t, p])] for t, p, _ in cases[:200] if t[-1] - t[0] >= 2.0]
    out = []
    for fn in (fc.predict, lambda h: fc.sample_paths(h, 256), lambda h: (fc.predict(h), fc.sample_paths(h, 256))):
        best = np.inf
        for _ in range(3):
            t0 = time.perf_counter()
            for h in hs:
                fn(h)
            best = min(best, (time.perf_counter() - t0) / len(hs))
        out.append(1000 * best)
    return out[0], out[1], out[2]


def both_table(new: dict, old: dict, title: str) -> str:
    """The evaluation of two models on the same cases as text: baselines once, then the old and the new forecaster."""
    rows = [title, '  horizon     n | const. velocity |  const. turn   | old forecaster   in 50  90 | new forecaster   in 50  90 |   best    exp',
            '                |   mean    p90   |   mean    p90  |   mean    p90               |   mean    p90               |   mean   mean']
    for k, h in enumerate(F.HORIZONS):
        if new['n'][k] == 0:
            continue
        rows.append(f'  {h:5.0f} s {new["n"][k]:5d} | {new["cv_mean"][k]:6.2f} {new["cv_p90"][k]:6.2f}   |'
                    f' {new["ctrv_mean"][k]:6.2f} {new["ctrv_p90"][k]:6.2f}  |' + ''.join(
                        f' {r["model_mean"][k]:6.2f} {r["model_p90"][k]:6.2f}      {100 * r["in50"][k]:4.0f} {100 * r["in90"][k]:3.0f} |'
                        for r in (old, new)) + f' {new["best_mean"][k]:6.2f} {new["exp_mean"][k]:6.2f}')
    return '\n'.join(rows)


def main():
    old = F.Forecaster.load(sys.argv[sys.argv.index('--old') + 1]) if '--old' in sys.argv else None
    out = Path(sys.argv[sys.argv.index('--out') + 1]).resolve() if '--out' in sys.argv else F.WEIGHTS
    modes = int(sys.argv[sys.argv.index('--modes') + 1]) if '--modes' in sys.argv else 0
    if modes and out == F.WEIGHTS:
        sys.exit('--modes needs --out FILE.npz: the shipped weights are the one-answer model')
    if '--eval' not in sys.argv:
        t0 = time.time()
        real = F.real_flights()
        if not real:
            print(f'no recorded flights in {F.REAL_TRACKS.relative_to(ROOT)}: training on simulated flights only')
        for f in sorted(F.REAL_TRACKS.glob('*_rtk.txt')):
            parts, i = F.load_rtk(f)
            sp = np.concatenate([np.linalg.norm(np.diff(q, axis=0), axis=1) / np.diff(t) for t, q in parts])
            print(f'{f.name}: {i["samples"]} samples over {i["seconds"]:.0f} s; dropped {i["glitches"]} GPS jumps, split at '
                  f'{i["gaps"]} holes, kept {i["kept_seconds"]:.0f} s of flying in {i["parts"]} stretches; speed median '
                  f'{np.median(sp):.1f}, 95 % under {np.quantile(sp, 0.95):.1f}, top {sp.max():.1f} m/s')
        path = F.save(F.train(seed=TRAIN_SEED, real=real, long='--long' in sys.argv, modes=modes), out)
        print(f'trained in {time.time() - t0:.0f} s, wrote {path} ({path.stat().st_size / 1024:.0f} kB)')
    fc = F.Forecaster.load(out)
    print(f'\n{"shipped weights" if out == F.WEIGHTS else out.name}: {int(fc.w.get("real_flights", 0))} recorded flights, {int(fc.w.get("real_cases", 0))} cases from them')
    print('Position error in metres (3D); "inside" / "in" = share of true positions inside the 50 % / 90 % region.')

    hist = F.LONG_S if fc.long or (old is not None and old.long) else F.HISTORY_S

    def show(cases, title, ground_z):
        res = F.evaluate(cases, fc, ground_z=ground_z)
        print(both_table(res, F.evaluate(cases, old, ground_z=ground_z), title) if old else F.format_table(res, title))

    sim = F.simulated_cases(600, TEST_SEED, long=hist > F.HISTORY_S)
    show(sim, '\na. Simulated flights not seen in training (600 flights, tracker noise 0.1 to 1.5 m, gaps)', 0.0)
    import json
    for tag, clip in (('b', 'eth_clip'), ('c', 'eth_long')):
        d = np.loadtxt(ROOT / 'examples' / clip / 'drone_truth.csv', delimiter=',', skiprows=1)
        gz = json.load(open(ROOT / 'examples' / clip / 'cameras.json'))['ground_z']
        show(F.track_cases(d[:, 0], d[:, 1:4], history_s=hist),
             f'\n{tag}. Real flight, {clip}, RTK positions at 10 Hz, exact ({d[-1, 0] - d[0, 0]:.1f} s, one flight)', gz)
        for nz in REAL_NOISE_M:
            cs = []
            for s in range(5):
                cs += F.track_cases(d[:, 0], d[:, 1:4], nz, np.random.default_rng(100 + s), history_s=hist)
            show(cs, f'\n{tag}. Real flight, {clip}, white noise of {nz} m per axis added (5 noise draws)', gz)
    print(f'\nstraight-flight probe, forward distance after 10 s: {probe(fc)}' + (f'\n  old forecaster: {probe(old)}' if old else ''))
    ms = bench(fc)
    print(f'\ninference with 15 s of track at 10 Hz: predict {ms[0]:.2f} ms, sample_paths(256) {ms[1]:.2f} ms, '
          f'both on the same track {ms[2]:.2f} ms (one core)')


if __name__ == '__main__':
    main()
