# Known limits

[← Back to the README](../README.md) · Previous: [Results](results.md) · See also: [Datasets](datasets.md)

What this does not do, or does not do well yet. Please read this before relying on the numbers.

**Not proven in the field**

* No measurement on a real Raspberry Pi. It ran on a Pi 4 (2 GB) with four cameras at EDTH Berlin, but frame rates
  and dropped frames were not logged. The speed numbers are from a 2-core x86 sandbox.
* No multi-day recording. False-alarm rates come from 18.5 minutes of held-out clutter video and a few hundred
  bird, plane and helicopter tracks. That is far too little to state a rate per day.
* No real birds at a real multi-camera site. A test on the FBD-SV-2024 bird dataset is prepared but not run yet.
* No real video with several drones at once and ground truth. The multi-drone numbers come from replays of real
  flights (3D) and from ground-truth motion with simulated detector errors (2D).

**Detection**

* Far drones (a few pixels) build up evidence slowly. 62% get the silent WATCH level within 10 s, 46% reach an
  alarm within 10 s.
* A drone that is already hovering when it first appears gives almost no motion signal and is not picked up. A
  drone that is already tracked is kept while it hovers.
* Night and infrared are only tested on synthetic noise and on single-camera public infrared clips.
* Cameras on aircraft that roll and turn are not supported: 18% of frames detected and 5 false alarms in 27
  minutes on NPS-Drones.

**Classification**

* Balloons are only half recognised (51% in simulation). A drone climbing straight and steadily for 10 s can
  look like a balloon; it is capped at a lower level but still shown.
* Turret cameras do not raise alarms on their own. There was no turret footage of non-drones to check such a rule.
* The camera-motion guard does not help against false alarms from a rolling camera, because it measures
  translation only.

**Tracking**

* With only two cameras, accuracy drops (0.25 m against 0.16 m with four) and there can be short multi-metre
  excursions at long range.
* Single-camera tracks have no range. Low cameras (about 1.5 m) put distant people exactly at the horizon, so
  they stay "unconfirmed, one camera" instead of "ground object". Cameras mounted higher solve this.
* Identity under heavy dropouts (half the detections missing plus 1 s gaps) is weak: IDF1 0.52.
* The turret keeps a cued target in 21 of 30 held-out clips.

**Setup**

* Every site needs commissioning: camera positions and orientations from a short calibration flight or from
  surveyed landmarks, and the ground level.
* The camera layout needs at least 10° between viewing rays over the protected area; `geometry_report` checks it.

## Grass, bushes and trees in the wind

Moving vegetation is the most common source of nuisance tracks on real sites. Each camera learns where its skyline is from the first frame (`AlarmManager.set_skyline`). A track seen by only one camera that sits below that skyline is labelled `background_clutter` and kept quiet until its own evidence reaches WATCH. A real drone flying low in front of trees therefore still alarms, but a few seconds later than it would against the sky. If the first frame is foggy or dark, the skyline estimate is poor: re-run `set_skyline` once the view is clear.

## Hovering drones

A drone that stops in mid-air gives no motion signal. When the 3D track says the drone is confirmed and (almost) not moving, the camera detector also looks for the strongest contrast peak inside the predicted area. This is only done for hovering tracks, because for moving tracks it pulled the track onto static clutter (on ETH it raised false positives from 0 to 14 frames). With the restriction, the ETH numbers are unchanged.

## The deep checker is optional and not shipped

`DeepChecker` takes any ONNX detector with YOLOv8-style output. No weights are included: models trained with
Ultralytics YOLO are AGPL-3.0 licensed, which does not fit this Apache-2.0 package. The numbers in results.md come
from such a model trained by us. It helps where motion cannot (a target that is still in the image) and does not
help with 1-3 px targets. Its turret rule was settled after one earlier held-out run (the dev clips were all kept
either way), so the 27/30 is slightly less clean than our other held-out numbers.

## A drone that climbs steadily looks like a balloon

The balloon rule (steady climb 0.3-5 m/s for 10 s, straight drift, no hard braking) also fits a drone that just
climbs. Since 1.3 such tracks stay visible (pink) instead of being greyed out, and a track that levels off after
climbing or flies down under control is latched as powered and can no longer be called a balloon. The alarm stays
demoted while it is labelled balloon. Found on the ETH winter recording, where the drone was hidden for ~8 s.

## Live alarm evidence before version 1.5

Up to 1.4 the alarm evidence never built up in live use: the tracker keeps each camera's history at the fusion rate
(15 Hz), the classifier learned from every frame (30 Hz), and a one-second window had too few points to be scored.
The offline numbers in [Results](results.md) were not affected (they compute features at the full frame rate), but
anyone running the live pipeline before 1.5 got no WATCH / possible drone / DRONE levels from it. Since 1.5 the live
history is interpolated to the training rate first. On the ETH clip the drone now reaches WATCH after 9 s and DRONE
after 12 s, and no other track goes above "flying"; on the ETH winter recording with people walking, no track reached
WATCH or higher. Live alarm behaviour has only been checked on these two recordings so far.

## Test data that was looked at

We tried to keep test data untouched. These are the places where that did not fully hold:

* **ETH dataset 2, second half.** The 480 px processing width and the hover cue were decided after runs on this
  test half. The CNN trained on the first half of the same four videos, so the ETH detection numbers are
  "same flight, later minutes", not "new place".
* **Halmstad.** The CNN trained on 2 of every 3 visible clips, picked by index, not by recording session. The
  sessions locked away for classifier v3 were therefore partly seen by the CNN, and the CNN score is one of the
  classifier's features: the locked-away numbers are a little optimistic for the image part.
* **Three drones at once.** The "twin-mix" result replays real GPS paths of single flights together and simulates
  the detections from them. It tests tracking and identity, not the detector.
* **Turret with deep checker.** The re-acquire rule was chosen after one held-out run (see [Results](results.md)).

Clean in this sense: CDnet held-out categories, ETH dataset 5 (winter), the Anti-UAV and NPS held-out clips for the
detector and tracker, and the bundled `examples/eth_clip` for the classifier (the classifier never trained on ETH).

## Behaviour layer and operator feedback

* The challenge scenario (3 minutes near a fuel depot, then towards a restricted zone) is tested with simulated track
  states, not video. On real video the layer runs on a 15 s clip with small zones; no long real loiter was available.
* A drone that is already hovering when it first appears is not detected by motion and may never be tracked; the
  cueing that keeps a hovering drone only works for tracks that already exist.
* Re-acquisition after a long gap is a guess from reachability (max speed × gap); with two objects in the area it can
  link the wrong one. The event says "probably".
* Operator labels are logged with features, but retraining from them is a manual step (notebook 05).
* The night switch (`auto_night`) exists but has not been validated on real night footage with drones.

## High-resolution front end (`hires=True`) is experimental
It finds drones of a few pixels in 1080p video that the 480 px image averages away, but with it forced on for the
bundled ETH clip two camera pairs lose their DRONE alarm (0+2: DRONE 14.1 s -> none; 1+3: 12.7 s -> none), while
cam 0 alone gains one (12.6 s) and cam 3 alone gets it earlier (12.6 -> 5.3 s). Four cameras and cam 2 alone are
unchanged. An earlier variant that fed zoomed CNN scores to the track classifier lost every 4-camera alarm. So it
is off by default and not switched on automatically for large inputs. Cost at 1920x1080, one x86 thread, detector
only: 11-13 ms per frame (8-10 ms without). Dusty ground under a low drone gives many false tracks (seq 3 above).

## Short clips, hand-held cameras, large aircraft
The alarm levels need about 9-12 s of evidence; 2.5-5 s clips end before WATCH. Hand-held footage of large aircraft
(the organisers' seq 1 and 2) is outside what this system is built for: fixed cameras and small targets.
The aircraft type (drone / airplane / helicopter) is not classified.

## Camera sway
Calibrated multi-camera sites now compensate a swaying mast (`Pipeline(sway=...)`, on by default with two or more
cameras): each camera records a reference view in its first second, which must be taken **at rest**; while the
camera's motion probe reports sustained motion, every detection is mapped back into the calibrated pointing and the
detector aligns consecutive frames. Emulated on the bundled clip (each camera shifted by up to 40 px sideways and
20 px up and down at 0.25-0.31 Hz, starting after 2 s): 4 cameras keep one ID, 0.28 m median error, possible drone and
DRONE at 11.2 s, but one other track reaches unconfirmed_object (the still clip's worst is background_clutter) (without compensation: 1.72 m, possible drone at 12.7 s, no DRONE, a stray flying_object). The still
clip gives exactly the old table; cost +0.3 ms per frame (95th percentile). Not covered: sway during the first second
(the reference would be wrong), and real mast footage. The earlier research prototype's "IDF1 0.997 at ±40 px" came
from a different implementation and is not claimed for this one. Single cameras switch to the moving-camera mode
instead (cam 2 alone under the same sway: DRONE at 6.25 s); calibrated cameras report `moving_suspect` and
`needs_recalibration` in `camera_modes()`.

## Aircraft type is not classified
A small type classifier (drone / airplane / helicopter) was trained on the EDTH Challenge 1 train split and failed
on unseen clips: on the valid split the airplane and the helicopter clip were both called "drone"; leave-one-clip-out
on train recognised 0 of 4 aircraft clips. Two clips per aircraft class are too few. Code and numbers:
[scripts/experiments/aircraft_type](../scripts/experiments/aircraft_type/README.md). Not shipped.

## Cameras fed at a lower frame rate
The detector now adapts its frame spacing to 12-22 fps. On the ETH clip fed at 15 fps, 4 cameras still reach DRONE
(11.9 s), but camera 2 alone, whose own rate is 50 fps, does not (WATCH and possible drone at 12.5 s, 4 IDs instead
of DRONE at 6.5 s). A single camera should run at its own rate where the computer allows it.

## Fine-tuning on the organisers' clips: higher recall, not shipped
A CNN fine-tuned on the EDTH Challenge 1 clips (scored leave one clip out) finds the aircraft far more often
(point recall 68 / 31 / 0 / 83 % instead of 0 / 0 / 0 / 40 %; MOTA / IDF1 / continuity -0.036 / 0.316 / 0.221
against the starter kit's -0.013 / 0.248 / 0.432, boxes from `dronetrack.boxes.object_box`) but delays the DRONE level on the ETH clip by 2 s or more, because the track classifier was fitted to the
shipped CNN and cannot be refitted without its training data. The numbers are in [models/experimental](../dronetrack/models/experimental/README.md); the weights are not published.

## Single-camera tracks start late
With one camera a 2D tracklet becomes a track only after 8 detections (`n_birth_single`, which waits for a second
camera), so on the organisers' short clips the first frames of every object are lost (14-40 frames). Starting
after 3 detections shows far more of the objects but floods hand-held footage with false tracks (organiser MOTA
-0.103 -> -0.467); starting early only when the tracklet's CNN evidence alone reaches the confirmation threshold
still made MOTA worse (-0.103 -> -0.157; with the experimental CNN -0.036 -> -0.084, continuity 0.221 -> 0.261).
Both are switches in TrackerConfig, off by default.

## Training on Halmstad did not carry over to the organisers' clips
A CNN fine-tuned on Halmstad visible clips (drones, airplanes, helicopters; per class 80 % of 10-clip blocks, 20 %
locked away) found airplanes and helicopters about twice as often on the locked Halmstad clips (recall 0.11 -> 0.28
and 0.12 -> 0.25) but made many more false tracks on helicopters; on the organisers' four labelled clips, looked at
once with the configuration frozen, it scored MOTA -2.03 / IDF1 0.05 / continuity 0.14. Refitting the track
classifier on Halmstad tracks with the shipped CNN did not reproduce the shipped classifier (DRONE on 5 instead of
15 of 20 locked drone clips), so it was not refitted. Scripts: scripts/train_halmstad/. Not used by default.

## One hand-held camera: what the tracker tail cannot do
The image-plane tracker tail (`dronetrack/mot2d.py`) writes tracks for recorded clips from one camera. On the
organisers' four labelled clips it is above the starter kit on MOTA and IDF1, and its track continuity is still about
half the starter kit's (0.195 against 0.432; [Results](results.md#image-plane-tracker-tail)). What it cannot do:
* **Point targets among parallax clutter.** A target of a few pixels has no texture to check, and under a hand-held
  camera its path is no proof either: things at another depth drift steadily against the stabilised frame just like a
  mover. A path rule for point targets was tried and removed. Such a target is written only if the pipeline itself
  confirms it for 1 s. The drone over the tree line (seq 3) never gets there and nothing is written for it.
* **The airplane clip (seq 2).** Nothing is written. The pipeline does not confirm the airplane (about 32×24 px) for a second, and the
  rule for large objects adds nothing on that clip.
* **Box quality on the helicopter (seq 1).** The helicopter is written since the rule for large moving objects, but
  that clip scores MOTA 0.093 by default and -0.14 with `--hires`. The scorer asks for IoU 0.5, and the box grown
  from a fragment of a 211×110 px helicopter does not always reach it.
* Below the skyline the rule for large objects does not apply at all. One moving camera cannot tell a mover from
  something at another depth there.

All of this was developed on the four labelled clips, so none of it is a test. The other four clips were checked by
eye only.

## The path forecaster has seen one airframe over one field
`dronetrack/forecast.py` is trained on simulated flights plus three recorded ones
([Datasets](datasets.md#data-behind-the-tracker-tail-the-path-forecaster-and-the-console)). All real flights it has
seen, and both clips it is tested on, are the same hexacopter over the same field, at up to 11 m/s. What follows
from that ([Results](results.md#retrained-with-real-flights-2811)):
* nothing is known from real data about another airframe, a fixed-wing, a drone in transit or speeds above 11 m/s;
  there the model is the simulator's;
* its mean error is only 2 to 5 % below the simulation-only model's on the 61 s clip, and at 5 s it is still off by
  about half the distance flown (16 to 18 m at 6 m/s). Beyond about 3 s a forecast is a region, not a position;
* with 1 m of position noise the constant-turn model is still better from 8 s on;
* the 50 % region now holds the truth 50 to 60 % of the time up to 10 s and is too wide beyond that;
* a model trained with more passes over the real flights was 15 to 35 % better on the clips and was not shipped: it
  had learned that drones turn back inside 100 m, which is true of that field only.

The forecast extrapolates motion. It does not know what the pilot intends, where the ground rises or where a
building stands. With under 1 s of track it is constant velocity with a wide spread.

## One timing test fails on a loaded laptop
`tests/test_runner.py::test_live_drops_instead_of_blocking` fails when the laptop is busy with other work. The cause
has not been investigated.
