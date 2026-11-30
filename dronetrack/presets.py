"""Ready-made tracker configurations.

default   the configuration all published numbers use: adaptive noise, clutter map, Markov miss model,
          dormant memory, likelihood-ratio re-identification (3D and 2D), strict re-ID in crowded scenes,
          no merging of tracks that are seen as separate detections in the same frame, 15 Hz fusion
ground    default + removal of tracks / depth hypotheses that are confidently below the ground
minimal   plain multi-view EKF without the identity machinery (for comparison)
"""
from .tracker import MultiViewTracker, TrackerConfig

_DEFAULT = dict(online_calib=False, adaptive_noise=True, obs_cov_mode=True, obs_max_std=1.5, dormant_time=15.0,
                clutter_map=True, miss_markov=0.9, tracklet_identity=True, reid_lr=True, reid_2d=True, reid_strict=True,
                codetect_guard=True, fusion_hz=15.0)
PRESETS = {
    'default': _DEFAULT,
    'ground': dict(_DEFAULT, ground_gate=True),
    'minimal': dict(online_calib=False),
}


def make_tracker(cameras, preset: str = 'default', **overrides) -> MultiViewTracker:
    """cameras: list of dronetrack.Camera. overrides: any TrackerConfig field (e.g. ground_z=12.3)."""
    cfg = dict(PRESETS[preset]); cfg.update(overrides)
    return MultiViewTracker(cameras, TrackerConfig(**cfg))
