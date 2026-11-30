# Using it

[← Back to the README](../README.md) · Previous: [Architecture](architecture.md) · Next: [How it works](how-it-works.md)

## Install

```bash
pip install -e .            # Python 3.10+; needs numpy, scipy, opencv-contrib-python-headless, onnxruntime, scikit-learn
pip install -e ".[notebook,train]"   # for the notebooks and for retraining (PyTorch)
python -m pytest -q         # 21 tests
```

## One camera, no calibration

```python
import cv2, dronetrack as dt

cap = cv2.VideoCapture('my_video.mp4')
W, H, fps = int(cap.get(3)), int(cap.get(4)), cap.get(5)
pipe = dt.Pipeline.single_camera(W, H, hfov_deg=60)     # field of view of your lens

f = 0
while True:
    ok, frame = cap.read()
    if not ok: break
    pipe.process(0, f / fps, frame)
    for obj in pipe.objects():
        px = obj['per_camera'][0]['pixel']               # where it is in the image
        print(f, obj['id'], obj['level'], px, obj['why'])
    f += 1
```

With one camera you get directions, not distances: `obj['range_observable']` is False and the metre values are
guesses. Alarm levels still work. `examples/run_on_video.py` is this loop plus drawing.

## Several cameras

Each camera needs its intrinsics (focal length, image centre, optionally lens distortion) and its pose (where it is
and where it looks). Units are metres, z points up.

```python
import numpy as np, dronetrack as dt

cams = [dt.Camera(cam_id=0, K=K0, R=R0, C=np.array([0, 0, 2.0]), width=1920, height=1080, dist=dist0),
        dt.Camera(cam_id=1, K=K1, R=R1, C=np.array([40, 5, 2.5]), width=1920, height=1080, dist=dist1)]
# or build R from a target point: dt.look_at(C, target)

pipe = dt.Pipeline(cams)
for cam_id, t, frame in stream:          # merge your streams in time order; frames need not be synchronised
    pipe.process(cam_id, t, frame)
objs = pipe.objects()
```

Every object has `id`, `pos` (m), `speed_mps`, `altitude_m`, `pos_sigma_m` (uncertainty), `seen_by`,
`per_camera` (pixel, distance, in view), `level` and `why`.

**Getting the pose.** `dronetrack.calibration` estimates camera poses from a short calibration flight or from a few
landmarks with known positions (`calibrate_from_flight`, `calibrate_from_landmarks`). `dt.geometry_report(cams, X)`
checks a layout for sample points `X` in the airspace you care about: below about 10° between two cameras' lines of
sight, distance becomes unreliable.

**Camera placement.** Two cameras at least 20–50 m apart, looking at the same airspace from different sides, are worth
more than four cameras on one pole.

## Using the parts on their own

`Pipeline` is a thin wrapper. If you already have your own detector or tracker, use only what you need:

```python
det = dt.CameraDetector(scale=480 / 1920)            # candidates + CNN for one camera
pts, scores, cued = det(grey_frame, rois=[])         # full-resolution pixels, drone scores

trk = dt.make_tracker(cams)                          # multi-camera 3D tracker
trk.update(cam_id, t, undistorted_pts, scores, det.last_attrs)

alarms = dt.AlarmManager(trk)                        # classifier + evidence + physics rules
for a in alarms.update(t): print(a['id'], a['tier'], a['why'])

t2d = dt.Tracker2D()                                 # image-plane tracker for one camera
```

## Zones and events

```python
from dronetrack.behaviour import BehaviourMonitor, BehaviourConfig, WorldZone, ImageZone

zones = [WorldZone('fuel depot', [(0, 0), (40, 0), (40, 30), (0, 30)],   # x, y in metres, site coordinates
                   max_altitude_m=60, near_m=60, kind='asset', loiter_s=180),
         WorldZone('restricted', [(200, 0), (260, 0), (260, 60), (200, 60)], kind='restricted'),
         ImageZone('gate', camera=0, polygon=[(100, 400), (300, 400), (300, 600), (100, 600)])]  # pixels, one camera
mon = BehaviourMonitor(zones, BehaviourConfig(min_level=('WATCH', 'possible_drone', 'DRONE', 'DRONE_single')))
for ev in mon.update(t, pipe.objects(t)):
    print(ev['t'], ev['track_id'], ev['type'], ev['reason'])   # entered, left, loitering, approaching, receding,
                                                               # track_lost, reacquired
mon.status()                                                   # dwell per zone, inside / approaching flags
```

* **Membership** is a probability: distance to the zone edge divided by the track's position uncertainty. "Entered"
  needs 90% for 1.5 s, "left" 10% for 1.5 s, so a drone hovering on the edge does not flicker in and out; a track with
  ±30 m uncertainty is never reported inside a 40 m zone.
* **Approaching** needs a closing speed above the track's own noise, arrival within `approach_eta_s` (30 s) and a
  heading mostly at the zone, so a drone circling a zone is reported as loitering, not approaching.
* **Re-acquisition**: when a track is lost longer than the tracker's ID memory (15 s) and a new one appears where it
  could have flown within `reacquire_s` (120 s by default), the new track is linked, the event says so, and observed
  dwell time carries over. The unseen gap is not counted as dwell.
* **Dwell** accumulates only across consecutive eligible observations near a zone. Time outside, below `min_level`,
  or without the position needed for that zone does not count. Missing position or filtered observations also
  interrupt entry / exit confirmation.
* **One-camera tracks** have no range: they can enter and loiter in `ImageZone`s, with direction-only explanations.
* Risk scores and actions are not in the core: see `examples/risk_contract.py` for an operator-side example.

## Operator in the loop

```python
pipe.feedback(track_id, 'drone')       # shown as DRONE from now on, reason "operator confirmed drone at …"
pipe.feedback(track_id, 'not_drone')   # 'dismissed'; back only after 10 s AND new evidence of 99:1
pipe.feedback(track_id, 'clear')       # undo
pipe.feedback_log                      # every decision with time, level, evidence and the track's features
```

Objects carry `operator` ('drone' / 'not_drone' / None). The log is the audit trail and a source of site-specific
labels for retraining the classifier (notebook 05).

## Record, replay, pictures, incident files

```python
from dronetrack.record import RunRecorder, RunRecording, incident_report
from dronetrack import viz

rec = RunRecorder(cameras, zones, ground_z)
rec.add(t, objs, events)                       # each step
rec.save('run.json.gz'); rec = RunRecording.load('run.json.gz')
fig = viz.dashboard(rec, t=120.0)              # map + 3D + event log (+ camera views with images_at=...)
viz.animate(rec, 'run.gif', step_s=1.0)        # or .mp4
incident_report(rec, track_id)                 # level changes with reasons, events, 3D path: JSON-ready
```

Lower-level drawing functions take a matplotlib axes: `site_map`, `draw_tracks`, `draw_events`, `scene_3d`;
`camera_overlay` draws zones (with lens distortion) and tracks into a camera frame with OpenCV;
`detector_stages` returns the motion, contrast and product maps of a frame. matplotlib comes with
`pip install -e ".[notebook]"`.

## Your own models

* **CNN**: `CameraDetector(scale, onnx_path='my_cnn.onnx')`. Input `x` is (N, 5, 24, 24) float in [0, 1]: frames
  t, t−2, t−4 and the two absolute differences. Output is one logit per crop.
* **Track classifiers**: `AlarmManager(trk, models=None, clf=my_whole_track_model, win_clf=my_window_model,
  feature_fn=dt.features.features_v3)`. Any scikit-learn style model with `predict_proba` works.
* **Deep checker for the turret**: `dt.DeepChecker('detector.onnx')` takes any ONNX detector with YOLOv8-style output.
  No weights are shipped (Ultralytics weights are AGPL-3.0). Read the decoy result in [Results](results.md) first.

**Retraining** on your own video: `dronetrack.train` cuts training crops from video with marked drone positions (or
pastes synthetic drones into drone-free video of your site), fine-tunes the CNN and exports it to ONNX, and turns
video into labelled tracks to train the classifiers. Notebooks [04](../notebooks/04_retrain_cnn.ipynb) and
[05](../notebooks/05_retrain_classifier.ipynb) walk through both. Retraining is also the way to get models you can use
commercially: see [Datasets](datasets.md) for the licences of the data the shipped models learned from.

## Turret

```python
turret = dt.TurretTracker(checker=None)               # or checker=dt.DeepChecker('detector.onnx')
turret.cue(frame, box)                                # box (x, y, w, h) from a fixed-camera track
box, ok = turret.update(next_frame)
```

## Settings worth knowing

| Setting | Where | Default | When to change |
|---|---|---|---|
| `process_width` | `Pipeline` | 480 | Lower for slower computers; the CNN was trained at 480 |
| `moving_camera` | `Pipeline`, `CameraDetector` | False | Cameras on a pan-tilt head or a vehicle |
| `hfov_deg` | `Pipeline.single_camera` | 60 | Your lens's horizontal field of view |
| `ground_z` | `Pipeline(..., ground_z=...)` | 0 | Height of the ground in your coordinate system |
| `auto_night` | `Pipeline` | False | Frame averaging and the night CNN when the image gets noisy; not validated on real night drone footage |

Next: [How it works](how-it-works.md) for the technical detail of every step.
