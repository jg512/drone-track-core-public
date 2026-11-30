"""Alarm evidence from several cameras: the optional weighting of each view by its apparent size."""
import numpy as np
import dronetrack as dt


class Clf:                                      # view 0 (left half of the image) says "not a drone", view 1 "drone"
    def predict_proba(self, X):
        p = 0.15 if X[0, 0] < 240 else 0.8
        return np.array([[1 - p, p]])


def evidence(blobs, weighted, seconds=4):
    """S after each half second for one track seen by the cameras in ``blobs`` (cam id -> blob side in camera px,
    or None for a detection without blob size). Cameras are 640 px wide, so a blob of 4 px is 3 px at the 480 px
    working width and one of 10 px is 7.5 px."""
    from dronetrack.tracker import Track3D, Hyp
    K = np.array([[500., 0, 320], [0, 500., 240], [0, 0, 1]])
    cams = [dt.Camera(i, K, np.eye(3), np.array([float(i), 0., 1.5]), 640, 480) for i in (0, 1)]
    trk = dt.make_tracker(cams)
    tr = Track3D([Hyp(np.array([0., 10., 20., 0., 0., 0.]), np.eye(6))], t=0., confirmed=True)
    trk.tracks = [tr]
    am = dt.AlarmManager(trk, models=None, win_clf=Clf(), cfg=dt.AlarmConfig(weight_views_by_size=weighted),
                         feature_fn=lambda d: np.array([np.mean([q[0] for q in d['xy']])]))
    tr.view_hist = {i: [] for i in blobs}
    S = []
    for k in range(1, 30 * seconds + 1):
        t = k / 30
        for i, b in blobs.items():
            tr.view_hist[i].append((t, 100. + 300 * i, 100., 0.9, None if b is None else (1.0, b * b, b, b)))
            tr.last_hit_cam[i] = t
        if k % 15 == 0:
            am.update(t)
            S.append(am.state[tr.id].get('S', 0.0))
    return np.array(S)


NO, YES = np.log(0.15 / 0.85), np.log(0.8 / 0.2)        # the two views' log-odds per window


def test_default_is_the_plain_mean_of_the_views():
    assert dt.AlarmConfig().weight_views_by_size is False
    S = evidence({0: 4, 1: 10}, weighted=False)
    assert np.allclose(np.diff(S), 0.5 * (NO + YES) / 2)         # the 3 px dot's "no" cancels the 7.5 px view's "yes"
    assert S[-1] < 0


def test_weighted_a_3_px_dot_does_not_cancel_a_view_that_resolves_the_object():
    S = evidence({0: 4, 1: 10}, weighted=True)
    assert np.allclose(np.diff(S), 0.5 * YES)                    # weight 0 at 3 px, 1 at 7.5 px
    assert S[-1] >= dt.AlarmConfig().sprt_a
    S = evidence({0: 7, 1: 10}, weighted=True)                   # 5.25 px: weight 0.5, so a third of the vote
    assert np.allclose(np.diff(S), 0.5 * (0.5 * NO + YES) / 1.5)


def test_weighting_is_an_average_not_a_sum_and_never_makes_evidence_from_nothing():
    for blobs in ({0: 4}, {1: 10}, {1: 4}, {0: 10, 1: 10}, {0: 20, 1: 30}, {0: 4, 1: 4}, {0: 2, 1: 3}, {0: None, 1: None}):
        a, b = evidence(blobs, weighted=False), evidence(blobs, weighted=True)
        assert np.allclose(a, b), blobs                          # one camera, equal weights, or all too small: unchanged
    S = evidence({0: 10, 1: 4}, weighted=True)                   # the large view says "no": the small "yes" does not count
    assert np.allclose(np.diff(S)[:3], 0.5 * NO) and S[-1] < 0
