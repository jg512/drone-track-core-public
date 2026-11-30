import numpy as np
from dronetrack import NuisanceClassifier

G = 9.81


def feed(states, dt=0.1):
    nc = NuisanceClassifier(ground_z=0.0); lab = None
    for i, (p, v) in enumerate(states):
        lab, why, _ = nc.update(1, i * dt, np.array(p), np.array(v), np.eye(3) * 0.04)
    return lab


def test_thrown_ball_is_recognised():
    s, p, v = [], np.array([0, 0, 1.5]), np.array([4.0, 0, 14.0])
    for i in range(25):
        s.append((p.copy(), v.copy())); v = v + np.array([0, 0, -G]) * 0.1; p = p + v * 0.1
    assert feed(s) == 'thrown'


def test_walking_person_is_ground_object():
    assert feed([((1.4 * i * 0.1, 0, 1.0), (1.4, 0, 0)) for i in range(50)]) == 'ground'


def test_hovering_drone_is_never_demoted():
    rng = np.random.default_rng(0)
    s = [((rng.normal(0, 0.2), rng.normal(0, 0.2), 20 + rng.normal(0, 0.2)), (rng.normal(0, 0.1), rng.normal(0, 0.1), 0)) for _ in range(150)]
    assert feed(s) is None
