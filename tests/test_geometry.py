import numpy as np
from dronetrack import geometry_report
from dronetrack.demo import load_sim


def test_geometry_report_on_sim_site():
    cams, _, gt = load_sim()
    X = gt['drones'][:, ::100].reshape(-1, 3)
    rep = geometry_report(cams, X)
    assert rep['frac_good_3d'] > 0.5
