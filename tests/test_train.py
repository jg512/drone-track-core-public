"""Retraining helpers and the live feature path."""
import numpy as np
import pytest
import dronetrack as dt
from dronetrack.demo import DATA, load_clip_gt


def _truth():
    return {f: [(x, y) for _, k, x, y in v if k == 'drone'] for f, v in load_clip_gt().items()}


def test_mine_crops_labels_drones():
    X, y = dt.train.mine_crops(DATA / 'sky_clip.mp4', _truth(), max_frames=80)
    assert X.shape[1:] == (5, 24, 24) and X.dtype == np.uint8
    assert 0 < y.sum() < len(y)


def test_tracks_and_classifier_round_trip(tmp_path):
    T = dt.train.tracks_from_video(DATA / 'sky_clip.mp4', _truth())
    T += dt.train.tracks_from_video(DATA / 'sky_clip.mp4', {}, paste_drones=2, seed=3)
    assert any(t['drone'] for t in T) and not all(t['drone'] for t in T)
    dt.train.train_classifier(T, out=tmp_path / 'c.pkl')
    kw = dt.train.load_classifiers(tmp_path / 'c.pkl')
    assert set(kw) == {'clf', 'win_clf', 'feature_fn'}


def test_shipped_cnn_loads_into_torch():
    torch = pytest.importorskip('torch'); pytest.importorskip('onnx')
    import onnxruntime as ort
    net = dt.train.load_shipped_cnn().eval()
    x = np.random.rand(4, 5, 24, 24).astype(np.float32)
    ref = ort.InferenceSession(str(dt.camdet.MODELS / 'cnn_detector.onnx')).run(None, {'x': x})[0]
    assert np.allclose(net(torch.from_numpy(x)).detach().numpy(), ref, atol=1e-4)


def test_live_history_is_resampled_to_the_training_rate():
    """The tracker keeps a view history at the fusion rate (15 Hz); the classifier learned from every frame (30 Hz).
    One second of live history must give a 30-sample window, or the evidence never builds up."""
    cam = dt.Camera(0, np.array([[500, 0, 320], [0, 500, 240], [0, 0, 1.0]]), np.eye(3), np.zeros(3), 640, 480)
    am = dt.AlarmManager(dt.make_tracker([cam]))
    vh = [(k / 15, 100 + k, 200.0, 0.9, (10.0, 4.0, 2.0, 2.0)) for k in range(16)]     # 1 s at 15 Hz
    d = am._hist_dict(vh, 0)
    assert len(d['f']) >= 29 and d['f'][1] - d['f'][0] == 1
