"""dronetrack: cheap multi-camera drone detection and 3D tracking.

Typical use:

    from dronetrack import Camera, CameraDetector, make_tracker, AlarmManager, rois_for
    trk = make_tracker(cameras)
    det = {c.id: CameraDetector(480 / c.w) for c in cameras}
    alarms = AlarmManager(trk)
    for cam_id, t, grey in frames:                       # frames from all cameras, in time order
        pts, scores, cued = det[cam_id](grey, rois_for(trk, trk.cams[cam_id]))
        trk.update(cam_id, t, pts, scores)
    tracks = trk.outputs()                               # 3D position, velocity, uncertainty, per-camera range
    levels = alarms.update(t)                            # per track: DRONE / possible_drone / ground_object ...
"""
from .camera import Camera, look_at
from .tracker import MultiViewTracker, TrackerConfig
from .presets import make_tracker, PRESETS
from .camdet import CameraDetector, rois_for
from .alarm import AlarmManager, AlarmConfig
from .nuisance import NuisanceClassifier
from .egomotion import PointingCompensator
from .geometry import geometry_report
from .tracker2d import Tracker2D, Tracker2DConfig
from .turret import TurretTracker
from .deepcheck import DeepChecker
from .pipeline import Pipeline
from . import train
from .views import OpView, View3D, skyline, track_style

try:
    from importlib.metadata import version as _v
    __version__ = _v("dronetrack")
except Exception:                     # running from a source checkout without installing
    __version__ = "1.6.1"
