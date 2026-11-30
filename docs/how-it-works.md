# How it works

[← Back to the README](../README.md) · Previous: [Using it](using-it.md) · Next: [Results](results.md)

This page goes through the pipeline in the order a frame travels through it; sections 7 to 9 are parts that sit
beside it (recorded clips, the path forecast, the operator console). Where an idea comes from
published work, the source is named at the end of the section.

## 1. Candidates in one camera (`detect.py`)

Each frame is scaled to about 480 px width. Two maps are computed:

* **Motion**: `min(|I_t − I_t−2|, |I_t − I_t−4|)`. Taking the minimum of two differences removes the "ghost" a
  moving object leaves at its old position.
* **Local contrast**: the larger of a white and a black top-hat with a ~9 px kernel. It responds to small dark
  or bright spots and ignores large smooth areas.

The score map is the geometric mean of the two, so a pixel needs to be moving *and* point-like. A threshold of
local mean + k × local spread (computed per 32 px block, a CFAR-style threshold) turns it into blobs.

Choosing which blobs to keep matters more than it sounds. In a busy scene there are hundreds of blobs per frame,
and only 30 go on to the CNN. Four rules keep a far drone in the running:

1. blobs larger than about 60 px (people, cars, branches) get their own budget of 5;
2. the image is split 4×4 and each cell gets a share of the remaining slots;
3. every pixel keeps a slow running estimate of how restless it is (trees, water) and needs a stronger
   response there;
4. blobs are ranked by peak / local threshold, not by raw peak.

The stabiliser for fixed cameras ignores shifts below 0.5 px. Without that dead zone it followed passing cars
and created edges all over the frame. In moving-camera mode the camera motion is the median of sparse optical
flow (Lucas–Kanade), and sharp pixels that stay still while the camera moves (burned-in text, crosshairs) are
masked.

Sources: frame differencing and top-hat filters are standard small-target methods from infrared search and
track; the CFAR idea comes from radar; Lucas & Kanade, 1981.

## 2. The CNN (`camdet.py`)

Each candidate is cut out as a 24×24 crop from frames t, t−2 and t−4, plus the two differences (5 channels),
normalised per crop. A small network (26k parameters, 140 KB as fp32 ONNX) gives a drone score. Blobs larger
than the crop are cut out at 2× or 3× the size and shrunk, so they look roughly like the small targets the
network was trained on.

Training data: ETH dataset 2 (first half of each of its four camera videos), Halmstad visible videos (with birds, planes and
helicopters as negatives), and about 115,000 crops of people, cars, leaves, snow and headlights from the CDnet
development categories with synthetic drones pasted onto those backgrounds.

Inside the predicted area of an already confirmed track the score threshold drops from 0.5 to 0.15. This is
what keeps a drone that hovers or fades out.

## 3. Multi-camera 3D tracking (`tracker.py`)

* Every camera frame is processed on its own, at its own timestamp (after a per-camera clock offset). One
  camera or twenty use the same code.
* A track is a constant-velocity extended Kalman filter in 3D, updated directly with pixel measurements. A
  track first seen by one camera carries a bank of hypotheses spread along the viewing ray in inverse depth.
  The bank collapses when a second camera sees the target, when a camera that should see a hypothesis doesn't
  (negative information), or over time from motion.
* Association is per camera: tracks are projected into the camera that produced the frame and matched to its
  detections with the Hungarian algorithm against a clutter model.
* Births: unexplained detections form short 2D tracklets per camera. Tracklets whose rays agree across cameras
  start a 3D track; a tracklet nobody confirms starts a single-camera track.
* Identity: when a track disappears it is kept for 15 s. A new track is compared with it using a likelihood
  ratio between "same object, coasted" and "new object". The decision is delayed until there is enough
  evidence, and is stricter when other objects are nearby. Two tracks that were matched to different
  detections in the same frame are never merged.
* Adaptive noise per camera, a per-camera clutter map, and a Markov model for misses complete it.

Sources: the asynchronous multi-camera EKF follows flydra (Straw et al., 2011). Inverse-depth parametrisation
comes from monocular SLAM (Civera et al., 2008). The Gaussian-sum bank is a standard multiple-hypothesis idea.

## 4. Single-camera areas (`tracker2d.py`)

Where only one camera sees the targets, identities are kept in pixels: constant-velocity Kalman filter,
Hungarian matching on Mahalanobis distance, confirmation after 3 of the first 5 frames, coasting for 1 s, a
physical speed limit, and an ID hand-over when a new track starts on the predicted path of one lost less than
2 s ago. On real multi-drone motion this kept identities much better than the 3D banks (docs/results.md).

## 5. Is it a drone? (`nuisance.py`, `features.py`, `alarm.py`)

**Physics first.** For tracks with a 3D position:

* height below 3 m with 95% confidence → ground object (people, cars, animals);
* acceleration close to (0, 0, −g) with no thrust for most of a short life → thrown object;
* steady climb of 0.3–5 m/s for 10 s, never braking or reversing, straight drift → balloon;
* a track that has hovered or manoeuvred like a powered aircraft for 2 s is locked and can't be demoted;
* a track that was airborne and comes down becomes "landed", not "ground".

**Then the classifier.** 36 features per camera view describe:

* motion: speed in body lengths per second, turning, straightness, acceleration;
* appearance over time: CNN score level and spread, size and aspect ratio;
* flicker: rotors and wings modulate brightness and blob area in different frequency bands;
* steadier motion (since 1.3): the same motion measures over a 0.4 s baseline instead of frame to frame, plus how
  much the path wiggles around its smoothed version, once for the last second and once for the last 3 s. For a
  3-pixel target, frame-to-frame motion is mostly position noise; the longer baseline is not.

A gradient-boosted classifier scores the last second every 0.5 s. The log-odds of all views of the track are
*averaged* (views of one object aren't independent evidence) and added up over time, a sequential
probability-ratio test.

* 9:1 → WATCH: silent, shown with reasons only.
* 99:1 → possible_drone, if a whole-track classifier doesn't veto.
* 99:1 and whole-track p ≥ 0.95 → DRONE.

The evidence for a track is frozen while every camera that sees it is moving fast.

Sources: Wald's sequential probability ratio test (1945); gradient boosting as in scikit-learn.

## 6. Cameras that move (`egomotion.py`, `turret.py`)

**Fixed cameras in wind.** At commissioning, the pixels with strong, steady texture (buildings, horizon) are
recorded. Each frame is then aligned to that reference by phase correlation on those pixels only. Detections
are mapped back to the reference pointing so the calibration stays valid.

**Turrets.** Motion-based detection doesn't work when the whole background moves. Once the fixed cameras have
a track, the turret is pointed at it and a CSRT correlation tracker (Lukežič et al., 2017) holds the target by
appearance. Detector candidates re-seed it after a loss. The turret is for confirmation only and doesn't raise
alarms.

## 7. Recorded clips from one camera: the image-plane tracker tail (`mot2d.py`, `boxes.py`)

**Why.** The 3D tracker is careful on purpose. With one camera it starts a track only after 8 detections, and the
console hides most single-camera tracks until something has judged them. That is right for an alarm system and wrong
for a recorded clip that is scored box by box: the first frames of every object are lost. The organisers' starter kit
scored better on continuity for exactly this reason. It runs a plain per-frame tracker and writes real boxes. The
tail gives the pipeline the same thing without touching detection or alarms.

**How.** It runs after the detector, on the detections of one clip:

* All tracks live in a camera-stabilised frame: image position minus the summed frame-to-frame shift that the
  detector measures itself in moving-camera mode. A hand-held pan then does not look like target motion.
* A track is an alpha-beta filter with constant velocity. Detections are matched with the Hungarian algorithm inside
  a gate of 4 px plus 1 px per missed frame (at the 480 px working width), plus half the box side, because a large
  aircraft is detected on its parts.
* Every detection starts a track at once. A track waits 1 s for its next detection.
* After the clip, `finalize()` drops tracks shorter than 1 s or detected in under a quarter of their frames, reports
  each remaining track from its first detection (the back-fill), interpolates the gaps, fits a straight line to the
  centre over 3 frames and takes a 1 s running median of the box size.
* Boxes come from `boxes.object_box`. The detector's blob on a 200 px helicopter is a small fragment, so `object_box`
  looks at a window around the point, separates foreground from a smooth background and returns the connected region.
  A track reports these grown boxes only if at least 75 % of its detections had one clearly larger than the blob.
  Otherwise it reports the blob, at least 3 px wide. Mixing the two frame by frame would make a 10 px target jump.

**Which tracks are written.** Length and hit ratio do not separate a drone from a tree line, dust or a cloud edge.
Two ways in are left:

1. The pipeline itself showed an object on the track for at least 1 s in total (`Pipeline.objects()` with
   `tentative=True`, without the quiet levels). The 3D tracker and its classifier stay the judge; the tail supplies
   the early frames, the gaps and the box.
2. Large objects only: the content of the box moves against the ring around it (`boxes.box_motion`: corners tracked
   with Lucas–Kanade forwards and backwards, inside the box against the median flow around it, by at least half a
   pixel) for 1 s worth of frames, and in most of those frames the box is above the skyline. The track is cut to
   the stretch where that holds, so smoke behind the aircraft or a cloud it passed is not written.

The eval script calls the first `--select confirmed` and both together `--select moving` (the default).

**What failed and was removed.**

* A path rule for point targets (steady drift against the stabilised frame, 6 times the scatter). A point target has
  no texture to check, and under a hand-held camera things at another depth drift steadily too (parallax). The rule
  found the drone over the tree line but wrote parallax clutter on the sky clip with `--hires` (MOTA on that clip
  0.53 → -1.05).
* Using the camera shift as the reference where a box has nothing around it wrote power lines on an unlabelled clip.
* Without the skyline condition the operator's own gun barrel, sliding over the far scene, was written as an aircraft.
* Merging tracks that sit on parts of one aircraft (`merge_comoving`) is in the code but never triggers on the
  eight clips.

Numbers and the list of settings chosen on the labelled clips: [Results](results.md#edth-2026-challenge-1-tracking-sequences-unseen-data-one-camera-each).
What it cannot do: [Limits](limits.md#one-hand-held-camera-what-the-tracker-tail-cannot-do).

## 8. Where will it be next? The path forecaster (`forecast.py`)

**Why.** The first predicted path in the operator console was hand-set: present speed, present turn rate, present
climb, with spreads chosen by hand. Its likelihoods were never checked against anything, and it assumes a turn goes
on forever. A forecast that an alert rests on should state how sure it is, and that statement should be measured.

**How.**

* Input: the last 3 s of a track's positions in world metres, any spacing. They are turned into a frame aligned to
  the present heading (x forward, y left, z up), so it does not matter where the drone is or which way it flies.
* Three small networks (two hidden layers each, averaged) predict the correction to a constant-velocity
  extrapolation at 1, 2, 3, 5, 8, 10, 15 and 20 s. Predicting only the correction means the network learns what
  physics does not give for free (a turn ending, a climb levelling off) and falls back to the plain extrapolation
  when it has nothing to say.
* A fourth network of the same shape predicts the size of the error that is left. That is the spread.
* The spread is scaled on a separate set of simulated flights so that one sigma holds 68 % per axis. The radii of
  the 50 % and 90 % regions are read off those flights too. A Gaussian is not assumed, because the errors have
  heavier tails than one.
* `sample_paths` draws smooth possible paths on a 0.25 s grid whose spread at each horizon is the predicted one.
  The draws are fixed, so a likelihood computed from them does not flicker.
* With under 1 s of history (or fewer than 4 points) the answer is constant velocity with a wide spread.
* Inference is three matrix products in numpy. scikit-learn is needed for training only.

**Training data.** Simulated flights only; [Datasets](datasets.md#data-behind-the-tracker-tail-the-path-forecaster-and-the-console)
says how many, why, and what that costs. `scripts/train_forecast.py` simulates, trains and writes
`models/forecast.npz` with fixed seeds, so the same run gives the same weights.

**What is measured.** On 600 held-out simulated flights the forecaster's mean error is below constant velocity and
constant turn at every horizon in the table, and the 50 % and 90 % regions hold 50 to 51 % and 90 to 91 %. On the
one real flight its mean error is below constant turn up to 8 s; at 10 s with noise added it is above. The 90 %
region holds there, the 50 % region is too tight. Table: [Results](results.md#path-forecaster-dronetrackforecastpy).

**What the one real flight can and cannot show.** It can show that a model trained on simulation is not useless on
a real multirotor in a steady turn, and that its wide region is not too narrow there. It cannot show more: 15 s give
3 to 5 independent samples at the long horizons, the flight is mostly one turn (where constant turn is close to
ideal), and it has no fixed-wing, no hover and no data beyond 10 s.

It extrapolates motion. It does not know what the pilot intends or where a building is.

Sources for the simulator's limits (data sheets, MIL-F-8785C for gusts, the 120 m open-category ceiling) are cited
in the comments at the top of `forecast.py`.

## 9. How the operator console uses the forecast

The console is outside the library and not part of this repository. In short: for every moving track with a 3D position it draws 256 paths from the
forecaster, 20 s ahead. The share of them that enter a zone is the likelihood of entering it. That likelihood sets
the behaviour class (INBOUND at 7 in 10, with a hold so it does not switch on and off), adds points to the site
policy's risk score and raises an alert ahead of the zone. The thresholds are set by hand.
