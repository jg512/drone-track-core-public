# drone-track-core

**Find, follow and judge small drones with ordinary cameras on a small computer.**

`dronetrack` is a Python library. You give it video frames from one or more fixed cameras. It gives you back every
flying object it sees, with an ID that stays the same, its position and speed in metres (when two or more cameras
see it), and a level that says how sure it is that the object is a drone.

There is no GPU anywhere in it. The neural network is 140 KB. One camera at 480 px costs 5–11 ms per frame on one
x86 CPU core in our tests (the target is a Raspberry Pi 4; it ran on one with four cameras at the hackathon, but no timings were logged there).

<p align="center">
  <img src="docs/assets/three_drones_4_cameras.gif" width="760" alt="Three drones tracked with four cameras, map and 3D view">
</p>
<p align="center"><sub>Three real drone flights replayed together, four cameras. Each drone keeps its ID and colour; the map and the 3D
view use the same colours as the boxes. Footage: ETH drone tracking dataset (CC BY-NC-SA 4.0).</sub></p>

## Start here

| If you want to… | Read |
|---|---|
| understand the idea, with no background in computer vision | [Beginner's guide](docs/beginners-guide.md) |
| see the parts and why each one is there | [Architecture](docs/architecture.md) |
| use it in your own project | [Using it](docs/using-it.md) |
| know the technical details of every step | [How it works](docs/how-it-works.md) |
| know how well it works, and how we measured that | [Results](docs/results.md) |
| know where it fails | [Limits](docs/limits.md) |
| find the data we used | [Datasets](docs/datasets.md) |
| read the papers it builds on | [References](docs/references.md) |
| know what a site costs | [What it costs](docs/cost.md) |
| play with it, look inside, retrain parts | [Notebooks](#notebooks) |

## The pipeline in one picture

<p align="center"><img src="docs/assets/architecture_v2.svg" width="680" alt="Architecture: cameras, motion and contrast, tiny CNN, 3D tracking, classifier, physics rules, alarm levels, zones and events, operator in the loop with the decision fed back as evidence, optional turret"></p>

1. **Motion × contrast** looks for small spots that move. This is cheap and finds almost every drone, plus a lot of
   leaves, birds and noise.
2. **A tiny CNN** looks at each spot for a moment (three frames, 24×24 pixels) and throws away most of the junk.
3. **3D tracking** combines all cameras with a Kalman filter and gives every object one ID.
4. **A classifier** watches each track for seconds: how it flies, how it looks, how it flickers. Evidence builds up
   over time before anything is called a drone.
5. **Physics rules** catch the things that fool the classifier: people and cars stay on the ground, a thrown ball falls
   like a ball, a balloon only ever climbs.
6. **Alarm levels**: WATCH (quiet, keep an eye on it), possible drone, DRONE, each with a plain-language reason
   ("drone evidence over 1000:1 after 12 s; 11 m above ground at 5.3 m/s; looks drone-like…").
7. **Behaviour and zones** (optional): entered / left a zone, loitering, approaching with closing speed and time to
   the edge, lost and picked up again, all with the position uncertainty taken into account.
8. **Operator in the loop** (optional): the operator confirms or dismisses a track; a dismissal lowers the alarm but
   new evidence can bring it back, and every decision is logged for review and retraining.

Risk scores and recommended actions are site policy and stay outside the core;
[`examples/risk_contract.py`](examples/risk_contract.py) shows the contract an operator app can use.

The same pipeline with real inputs and outputs: one frame of the bundled real flight through every stage
(`scripts/make_pipeline_example.py --operator 12.5`; the version without the operator panel is
`docs/assets/pipeline_example.png`):

<p align="center"><img src="docs/assets/pipeline_example_v2.png" width="900" alt="One real frame through the pipeline: camera frame, motion, contrast, motion x contrast with candidates, CNN crops with scores, 3D track against GPS, features, evidence over time, the output with its reason, zone events"></p>

The [beginner's guide](docs/beginners-guide.md) explains each step and the reason for it in plain words. The
[architecture page](docs/architecture.md) has a detailed diagram with the input, algorithm and output of every step.

## Try it in two minutes

```bash
git clone https://github.com/jg512/drone-track-core-public.git && cd drone-track-core-public
pip install -e '.[test,notebook]'
python -m pytest -q                                          # includes the real-video regressions
python -m pytest -q -m "not slow"                            # skip the real-video regressions
python examples/run_on_video.py dronetrack/data/sky_clip.mp4 out.mp4   # annotate the bundled test clip
```

`examples/run_on_video.py` works on any video from one fixed camera: point it at your own file.

```python
import dronetrack as dt

pipe = dt.Pipeline(cameras)              # calibrated cameras, or dt.Pipeline.single_camera(width, height)
for cam_id, t, frame in stream:          # frames from all cameras, timestamps in seconds
    pipe.process(cam_id, t, frame)
    for obj in pipe.objects(t):
        print(obj['id'], obj['level'], obj['pos'], obj['speed_mps'])
```

Zones, events, the operator and pictures:

```python
from dronetrack.behaviour import BehaviourMonitor, WorldZone
from dronetrack.record import RunRecorder, incident_report
from dronetrack import viz

depot = WorldZone('fuel depot', [(0, 0), (40, 0), (40, 30), (0, 30)], max_altitude_m=60, near_m=60,
                  kind='asset', loiter_s=180)
mon = BehaviourMonitor([depot]); rec = RunRecorder(cameras, [depot], ground_z)
...
objs = pipe.objects(t); events = mon.update(t, objs); rec.add(t, objs, events)
pipe.feedback(track_id, 'not_drone')                     # operator: 'drone', 'not_drone' or 'clear'
viz.dashboard(rec, t)                                    # map + 3D + events (+ camera views)
incident_report(rec, track_id)                           # facts for an incident file, as JSON
```

<p align="center"><img src="docs/assets/zones_real_flight.gif" width="820" alt="Real flight with a depot and a restricted zone: map, 3D view, events and the zones drawn into four camera images"></p>
<p align="center"><sub>The real 4-camera flight with a small depot and restricted zone placed into the site
(<code>examples/zones_demo.py --scenario eth</code>). The challenge scenario (3 minutes near a fuel depot, then
towards a restricted zone) is <code>--scenario loiter</code>, with simulated track states.</sub></p>

More in [Using it](docs/using-it.md): calibrating cameras, the single-camera mode, zones and events, the operator in
the loop, the turret helper, and swapping in your own models.

## Notebooks

All notebooks are stored with their outputs, so you can read them on GitHub without running anything.

| Notebook | What you do in it |
|---|---|
| [01 Quickstart](notebooks/01_quickstart.ipynb) | the pipeline in five lines, then each part on synthetic data |
| [02 Inside the detector](notebooks/02_detector_explained.ipynb) | the motion, contrast and motion × contrast maps, the threshold and the CNN crops, on a synthetic and a real clip, zoomed in on the drone; false peaks per map; change the settings and watch the effect |
| [03 Tracking and alarms](notebooks/03_tracking_and_alarms.ipynb) | follow a real flight: 3D track against GPS, the 36 features, evidence building up to an alarm |
| [04 Retrain the CNN](notebooks/04_retrain_cnn.ipynb) | cut training crops from your own video (or paste synthetic drones into it), fine-tune, export to ONNX, compare |
| [05 Retrain the classifier](notebooks/05_retrain_classifier.ipynb) | turn your video into labelled tracks, train the two track classifiers, compare with the shipped ones |
| [06 End-to-end pipeline](notebooks/06_end_to_end_pipeline.ipynb) | four real cameras through every step, with annotated views, map, 3D, accuracy, alarm timeline, timing and an exported video |
| [07 Zones, views, operator](notebooks/07_zones_projections_operator.ipynb) | zones with near and warning-time rings in 2D, 3D and every camera image; the challenge scenario; operator feedback on the real flight; an incident file |

<p align="center"><img src="docs/assets/four_cameras_end_to_end.gif" width="720" alt="Four cameras, end to end"></p>
<p align="center"><sub>Exported by notebook 06: four cameras, one real flight, ID and alarm level on every box. Footage: ETH
dataset 2 (CC BY-NC-SA 4.0).</sub></p>

The real 4-camera clip used in 03–06 is in [`examples/eth_clip`](examples/eth_clip/README.md): video, calibration,
timestamps and GPS ground truth for every frame. Retraining code is in `dronetrack.train`.

## How good is it

All on public data, no tuning per dataset. Settings were chosen on development data; where a choice was made after
looking at test data, [Limits](docs/limits.md#test-data-that-was-looked-at) says so. Full tables in
[Results](docs/results.md). `scripts/eval/eth_clip_eval.py` regenerates the bundled-clip table without any download;
the full-dataset numbers come from experiment scripts that are not yet ported into this repository.

| What we tested | Result |
|---|---|
| Real flight, 4 cameras, RTK ground truth (ETH, second half of the flight) | ID accuracy (IDF1) 0.91, 0 false tracks, 0.16 m median position error |
| Same flight, only 2 cameras | IDF1 0.90, 0.25 m |
| Three real flight paths replayed together (detections simulated from GPS) | IDF1 0.97, no drone ever took over another one's ID |
| Close drones, under 20 m (Halmstad, cross-validated) | 20–21 of 21 reach DRONE |
| Medium drones, 20–60 m | 75–84% reach DRONE, 91% possible drone |
| Far drones, beyond 60 m (a few pixels) | 24–29% reach DRONE, 42–46% possible drone |
| Birds, planes, helicopters wrongly called DRONE | 0.5–0.6% of tracks (2 of 135 on a locked-away part) |
| Live pipeline on the bundled 4-camera clip (regression-tested) | DRONE after 12 s with the reason shown, nothing else above "flying" |
| Non-drone tracks crossing the alarm bar, one camera, cross-validated | 18 of 1745 = 1.0%; an empirical check, not a deployment guarantee; [calibration check](docs/results.md#is-991-really-991-calibration-check) |
| People, cars, trees, snow, night, 18.5 min (CDnet, held out) | 0 false DRONE alarms |
| Tracker tail on the four labelled EDTH Challenge 1 clips, one camera each (organisers' data, not public; development data, settings were chosen on these clips) | MOTA 0.123, IDF1 0.338, track continuity 0.195; starter kit -0.013 / 0.248 / 0.432. Continuity is about half the starter kit's; two of the four clips get no track at all |
| Path forecaster, trained on simulated flights plus three recorded ones, tested on 61 s of another flight of the same drone (RTK, 0.3 m noise added) | mean error 4.3 m at 2 s and 17.6 m at 5 s against 4.9 m and 19.9 m for constant turn; level at 10 s; the 50 % region holds the truth 50 to 60 % of the time. One airframe over one field |

<p align="center">
  <img src="docs/assets/winter_site_people.gif" width="760" alt="Winter site with people walking, drone tracked">
</p>
<p align="center"><sub>Winter site with people walking around. People stay unmarked, the drone keeps its ID. Footage: ETH
dataset 5 (CC BY-NC-SA 4.0).</sub></p>

**Not proven yet:** measured frame rates on a Raspberry Pi (it ran on a Pi 4 with four cameras at the hackathon, without logging), several days at one real site, and a bird test with a large bird
dataset. Far drones are the weak spot. [Limits](docs/limits.md) has the full list; please read it before you rely on
any of this.

## What it costs

About **US$300–435 in hardware** for a site with four cameras: a Raspberry Pi 4 (2 GB), four PoE IP cameras, a PoE
switch and small parts. If the site already has IP cameras, the new hardware is just the computer. A whole site draws
roughly 20–35 W. No cloud, no subscription, no GPU.

Computing, measured on one laptop-class CPU core (pinned) with the 4-camera ETH clip: 9.9 ms per camera frame
(95th percentile 13.9 ms), under 300 MB of memory. The detector adapts its frame spacing to the camera's rate (12 fps
and up). Projected to a Raspberry Pi 4 (3.75x slower, keeping two cores free): **two cameras at 15 fps or one at
30 fps per Pi 4; four cameras need a Pi 5 or two Pi 4s; a Raspberry Pi 2 might carry one camera in a low-end profile with no margin, unproven**. These are projections. At EDTH Berlin the pipeline ran on one Raspberry Pi 4 (2 GB) with four cameras, but frame rates and dropped frames were not logged, so the projection stands until someone measures it. Details: [What it costs](docs/cost.md).

## What is in the box

```
dronetrack/          the library
  pipeline.py        Pipeline: frames in, objects with levels out (start here)
  detect.py          motion × contrast maps and candidate selection
  camdet.py          per-camera detector: candidates + CNN + cueing
  tracker.py         multi-camera 3D tracker (Kalman filter)
  tracker2d.py       image-plane tracker for areas only one camera sees
  mot2d.py           image-plane tracker tail for recorded clips from one camera: tracks from the first detection
  boxes.py           object box around a track point; does the box content move against its surroundings
  forecast.py        path forecaster: where a track will be in 1 to 20 s, with its spread (trained on simulation)
  features.py        track features for the classifier
  alarm.py           alarm levels, reasons, operator feedback, the skyline (grass) rule
  behaviour.py       zones, loitering, approaching, entry / exit, re-acquisition (events)
  record.py          record a run, replay it, incident report
  viz.py             2D map, 3D scene, camera overlays, detector maps, animations (matplotlib)
  nuisance.py        physics rules: ground, thrown, balloon, powered flight
  turret.py          turret / zoom camera helper
  deepcheck.py       optional plug-in for a single-frame detector (no weights shipped)
  train.py           retrain the CNN and the track classifiers on your own video
  calibration.py     camera pose from a calibration flight or landmarks
  views.py           map and 3D views for demos
  models/            the CNN (ONNX), the track classifiers, the forecaster's weights (forecast.npz)
  data/              small synthetic test clip and 4-camera scene
examples/            run_on_video.py, zones_demo.py, risk_contract.py (operator-side example),
                     eth_clip/ (real 4-camera flight with ground truth)
notebooks/           01–07, see above
scripts/eval/        eth_clip_eval.py (bundled-clip table), calibration_check.py (is 99:1 really 99:1),
                     cuas_c1_mot2d.py (tracker tail on the EDTH Challenge 1 clips; needs the organisers' data)
scripts/train_forecast.py  simulate flights, train the path forecaster, test it on the bundled real flight
requirements-lock.txt  the exact versions the tests and notebooks were run with
docs/                the guides linked above
tests/
```

## Licence

Code: Apache-2.0. The preview animations in `docs/assets` and the clip in `examples/eth_clip` come from the ETH
dataset and keep its CC BY-NC-SA 4.0 licence (attribution, non-commercial). The model files were trained on public datasets with their own terms, some non-commercial: for commercial use,
retrain on your own footage. [Datasets](docs/datasets.md) lists every source and its licence.

Built during the European Defence Tech Hackathon (EDTH) as the core of a low-cost drone warning system for civilian
sites. The operator console the team built on top of it at the hackathon is not part of this repository. Where the
docs mention "the console", they mean that application.
