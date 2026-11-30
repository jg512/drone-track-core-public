import numpy as np
import pytest

mpl = pytest.importorskip('matplotlib')

from dronetrack import viz
from dronetrack.behaviour import BehaviourMonitor, WorldZone, ImageZone, _signed_distance
from dronetrack.camera import Camera, look_at
from dronetrack.record import RunRecorder, RunRecording


def _cam(i=0, C=(-60.0, -60.0, 2.0)):
    K = np.array([[800.0, 0, 640], [0, 800.0, 360], [0, 0, 1]])
    return Camera(i, K, look_at(np.array(C), np.array([20.0, 15.0, 10.0])), np.array(C), 1280, 720)


ZONES = [WorldZone('depot', [(0, 0), (40, 0), (40, 30), (0, 30)], max_altitude_m=50, near_m=20, kind='asset'),
         WorldZone('restricted', [(100, 0), (140, 0), (140, 40), (100, 40)], max_altitude_m=80)]


def _run():
    cams = [_cam(0), _cam(1, (180.0, -60.0, 2.0))]
    rec = RunRecorder(cams, ZONES + [ImageZone('gate', 0, [(10, 10), (100, 10), (100, 100)])], ground_z=0.0)
    mon = BehaviourMonitor(ZONES)
    for k in range(60):
        t = k * 0.5
        o = dict(id=1, pos=np.array([20 + 4 * t, 15.0, 30.0]), vel=np.array([4.0, 0, 0]), cov=np.diag([1, 4, 1.0]),
                 pos_sigma_m=2.0, range_observable=True, speed_mps=4.0, altitude_m=30.0, level='DRONE', why='test',
                 per_camera={0: dict(pixel=[640.0, 300.0])})
        o2 = dict(id=2, pos=None, range_observable=False, level='DRONE_single', per_camera={1: dict(pixel=[300.0, 200.0])})
        rec.add(t, [o, o2], mon.update(t, [o, o2]))
    return rec


def test_buffer_polygon_is_at_distance():
    P = np.array([(0, 0), (40, 0), (40, 30), (0, 30)], float)
    B = viz.buffer_polygon(P, 12.0)
    d = np.array([_signed_distance(P, b) for b in B])
    assert np.allclose(d, -12.0, atol=1e-6)


def test_cov_ellipse_axes():
    E = viz.cov_ellipse(np.diag([9.0, 1.0]), n_sigma=2.0, n=400)
    assert abs(np.abs(E[:, 0]).max() - 6.0) < 1e-3 and abs(np.abs(E[:, 1]).max() - 2.0) < 1e-3


def test_overlay_draws_zone_corners_where_the_camera_projects_them():
    cam = _cam()
    img = np.zeros((720, 1280, 3), np.uint8)
    out = viz.camera_overlay(img, cam, [ZONES[0]], [], ground_z=0.0, distort=False)
    walls, bottom, top = viz.zone_prism(ZONES[0], 0.0)
    px, z = cam.project(np.vstack([bottom, top]))
    hit = 0
    for (u, v), zz in zip(px, z):
        if zz > 0 and 2 <= u < 1278 and 2 <= v < 718:
            hit += 1
            assert out[int(round(v)) - 2:int(round(v)) + 3, int(round(u)) - 2:int(round(u)) + 3].any()
    assert hit >= 4


def test_recording_round_trip(tmp_path):
    rec = _run()
    p = tmp_path / 'run.json.gz'
    rec.save(p)
    r2 = RunRecording.load(p)
    assert len(r2.frames) == len(rec.frames) and len(r2.zones) == 3
    assert np.allclose(r2.trail(1, 10.0), rec.trail(1, 10.0))
    assert [e['type'] for e in r2.events_until(99)] == [e['type'] for e in rec.events_until(99)]
    assert np.allclose(r2.cameras[1].R, rec.cameras[1].R)


def test_dashboard_and_animation_smoke(tmp_path):
    rec = _run()
    imgs = {0: np.zeros((180, 320, 3), np.uint8), 1: np.zeros((180, 320, 3), np.uint8)}
    fig = viz.dashboard(rec, 20.0, extent=((-80, -80), (200, 80)), images_at=lambda t: imgs)
    fig.canvas.draw()
    n = viz.animate(rec, tmp_path / 'a.gif', step_s=10.0, extent=((-80, -80), (200, 80)), dpi=40)
    assert n == 3 and (tmp_path / 'a.gif').stat().st_size > 1000


def test_detector_stages_shows_a_moving_dot():
    from dronetrack.detect import FusedDetector
    rng = np.random.default_rng(0)
    frames = []
    for k in range(6):
        g = np.full((120, 160), 150, np.uint8) + rng.integers(0, 3, (120, 160)).astype(np.uint8)
        g[60:63, 40 + 4 * k:43 + 4 * k] = 40
        frames.append(g)
    st = viz.detector_stages(FusedDetector(), frames)
    assert st['fused'].shape == (120, 160)
    y, x = np.unravel_index(np.argmax(st['fused']), st['fused'].shape)
    assert abs(y - 61) <= 3 and abs(x - 61) <= 4


def test_incident_report_follows_linked_tracks():
    from dronetrack.record import incident_report
    rec = _run()
    rep = incident_report(rec, 1)
    assert rep['highest_level'] == 'DRONE' and rep['path'] and rep['zones_involved']
    assert {'entered', 'left'} <= {e['type'] for e in rep['events']}
    import json; json.dumps(rep)
