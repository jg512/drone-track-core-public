# Results

[← Back to the README](../README.md) · Previous: [How it works](how-it-works.md) · Next: [Limits](limits.md)

All numbers come from public datasets or our simulator. Everything was measured on a 2-core x86 sandbox, not
yet on a Raspberry Pi. Held-out means the data was not used for training or for choosing any setting, and was
scored once per frozen configuration.

## Accuracy and identity

| Test | Data | Result |
|---|---|---|
| 4 cameras, end to end from video | ETH dataset 2, second half of the flight, RTK truth | IDF1 0.91, 0 false tracks, median error 0.16 m |
| 3 cameras | same | IDF1 0.91, 0 false tracks, 0.20 m |
| 2 cameras | same | IDF1 0.90, 0.25 m, one 0.6 s stretch with 2.7 m error |
| 3 drones at once | real ETH flights replayed with time offsets ("twin-mix"), RTK truth for every drone | IDF1 0.97, 0 hijacks, 0.13 ID switches per 10 drone-minutes |
| Winter flight, 4 of 6 cameras | ETH dataset 5 | median error 0.43 m |
| Wind sway ±40 px | bundled clip, emulated sway after a still first second, `sway` compensation (default with 2+ cameras); earlier prototype figure IDF1 0.997 not claimed | 1 ID, 0.28 m, DRONE at 11.2 s (without: 1.72 m, no DRONE) |
| Error against range | ETH | about 0.3–0.4% of the distance |

The 3-drone number comes from a replay of real single-drone flights, not from video of several drones at once.

## Bundled clip, every camera subset (regenerate with `scripts/eval/eth_clip_eval.py`)

15 s of the ETH dataset-2 test half (`examples/eth_clip`), the live `Pipeline` with alarm levels, checked every
0.25 s. "Worst other track" is the highest level any track that never matched the drone reached.

| cameras | WATCH | possible drone | DRONE (one camera: DRONE_single) | drone track IDs | median 3D error | worst other track |
|---|---|---|---|---|---|---|
| 0,1,2,3 | 9.1 s | 11.2 s | 12.2 s | 1 | 0.16 m | background_clutter |
| 0,1,2 | 9.6 s | 11.1 s | no | 1 | 0.19 m | background_clutter |
| 1,2,3 | 6.1 s | 8.6 s | 14.7 s | 1 | 0.26 m | - |
| 0,2 | 9.1 s | 10.7 s | 14.1 s | 1 | 0.14 m | unconfirmed_object |
| 1,3 | 5.5 s | 12.7 s | 12.7 s | 1 | 0.25 m | - |
| 0 | 11.8 s | 12.0 s | no | 2 | - | background_clutter |
| 1 | no | no | no | 3 | - | - |
| 2 | 6.2 s | 6.5 s | 6.5 s | 2 | - | - |
| 3 | 11.5 s | 12.6 s | 12.6 s | 2 | - | - |

Camera 1 alone sees the drone small and against bright clouds and never gets past "flying"; with any second camera
the drone is found. Three cameras 0,1,2 reach possible drone but not DRONE in these 15 s. One clip is a small
sample: read this as a regression check, not a benchmark.

## Identity with several real drones (association only)

Data: NPS-Drones (real drones, 2–5 at once). The camera sits on an aircraft and rolls, which isn't our use case.
So only the identity part was tested:

* ground-truth drone centres, stabilised with per-frame similarity transforms;
* degraded with a fixed grid of detector errors (recall, pixel noise, false detections, dropout bursts).

Settings were chosen on 34 development clips; 16 held-out clips (10 with several drones) were scored once.

| Condition | 3D tracker, one camera | simple linker | image-plane tracker |
|---|---|---|---|
| recall 0.9, 1 px noise | 0.67 | 0.92 | **0.91** |
| recall 0.7, 2 px, 1 false detection per frame | 0.59 | 0.75 (8.8 ID switches/min) | **0.75 (2.3/min)** |
| recall 0.5 plus 1 s dropouts | 0.27 | 0.34 | **0.52** |

IDF1 on clips with several drones. These are tracker numbers, not end-to-end numbers.

## Drone or not (single camera)

Halmstad visible videos (~10 s clips), grouped 5-fold cross-validation by clip, three repeats:

| | DRONE level | possible_drone | WATCH (silent) |
|---|---|---|---|
| close drones | 20–21/21 | 21/21 | 100% within 10 s |
| medium drones | 75–84% | 91% | 93% within 10 s |
| far drones | 24–29% | 42–46% | 62% within 10 s |
| bird / plane / helicopter tracks raising the level | 0.5–0.6% | about 1.6% | 5/285, 6/145, 4/226 |

Time to the possible_drone level from the start of the track: close 100% within 5 s (median 2.0 s), medium
90% within 5 s (2.2 s), far 46% within 10 s (3.5 s). 13 of the far clips ended before a decision.

A check for shortcuts: in Halmstad the drone clips all come from a still camera while helicopter clips often
pan. On still-camera clips alone the classifier scores the same (AUC 0.977 against 0.975 overall) and has 0
false DRONE alarms on 399 still-camera non-drone tracks. So it hasn't learned "moving camera means no drone".

## Clutter: people, cars, trees, water, snow, night

CDnet 2014 was split by category before the first run:

* development: baseline, shadow, camera jitter, fall, snowfall, one night video;
* held-out: everything else outdoor.

| Held-out test | Before (v1.0) | Now |
|---|---|---|
| false alarms in 18.5 min without drones | 0 | 0 |
| synthetic drones pasted into the same scenes, alarmed | 6/63 | 33/63 |
| synthetic drones detected per frame | 10% | 51% |

A drone shape that never appeared in training gave similar numbers, so the gain isn't the network memorising
our sprite. 18.5 minutes with no false alarm only bounds the rate at about 10 per camera-hour; it does not
prove a low rate.

## Turret

Anti-UAV infrared clips (telephoto turret following the drone, text burned into the image).

| | development clips 1–15 | held-out clips 16–45 |
|---|---|---|
| detector-based tracking from the cue | 1–2/15 | 5/30 |
| CSRT appearance tracking, full resolution | 15/15 | **21/30** |
| CSRT, half resolution | 12/15 | 19/30 |

The cue was the ground-truth box in the first visible frame; a real cue from the fixed cameras is less exact.
Failures are total losses, not drift.

## Speed

Throughput measurement from the earlier research prototype (4 cameras fed at 15 fps, 480 px, 2 x86 cores: 0 dropped
frames, 99th percentile latency 33 ms, 35% CPU, 223 MB). It measures speed only: fed at 15 fps instead of their own
25-50 fps, this pipeline loses the 4-camera alarms (`scripts/eval/eth_clip_eval.py --hz 15`). Current per-frame cost
and the Pi projection (one camera at 30 fps per Pi 4, projected): [What it costs](cost.md). Not measured on a Pi.


## Optional deep checker (version 1.2)

A small single-frame detector (YOLOv8n at 416 px) used as a class-agnostic "is something there?" check. Trained on
Halmstad, Anti-UAV dev clips, NPS dev clips and CDnet with pasted drones; never on ETH. Per-frame recall on held-out
clips:

| test set | our detector | checker | both | false detections per frame (ours / checker) |
|---|---|---|---|---|
| Anti-UAV IR, camera follows the drone (target nearly still in the image) | 0.56 | 0.61 | 0.84 | 5.1 / 0.06 |
| ETH dataset 2 (never used in training) | 0.98 | 0.46 | 0.99 | 0.30 / 0.02 |
| Halmstad visible, distant drones | 0.93 | 0.86 | 1.00 | 0.28 / 0.06 |
| Halmstad visible, bird / airplane / helicopter clips | - | - | - | 0.9-8.0 / 0.5-1.3 |
| NPS, moving camera, 1-3 px drones | 0.15 | 0.00 | 0.15 | 4.2 / 0.07 |

"Our detector" false detections are candidates before tracking; most never become tracks. The checker, used
class-agnostically, fires on birds and aircraft about once per frame: it must not feed the fixed-camera
pipeline as ordinary detections (that would break the false-alarm results). It is used only by the turret.

The same model trained on Halmstad only found 42% on ETH and 1% on Anti-UAV: a deep detector trained on one dataset
does not carry over. The multi-dataset model calls the ETH drone a bird, which is why it is used class-agnostically.

Turret on 30 held-out Anti-UAV clips: 27/30 kept with the checker every 5th frame, 21/30 without (26/30 with
the distance gate added later). Read this as
promising, not settled: the dev clips were kept 15/15 either way, so the re-acquire rule and its settings were
chosen after one earlier held-out run (an earlier rule scored 21/30), and 30 clips is a small sample (6 gained,
0 lost). Anti-UAV clips also hold a single object; see the distractor test below.

Cost per call at 416 px is about 6x our whole per-frame detector (x86, one thread), so it runs rarely.

## Resolution

Processing ETH at 960 px instead of 480 px made things worse (IDF1 0.91 -> 0.87, false-positive frames 0 -> 38,
detector 4x slower): finer texture produces clutter the CNN, trained at the 480 px scale, does not reject. Halmstad
at its native 640 px brought no gain. Processing ETH at 240 px (drones look twice as far away) drops coverage from
0.84 to 0.69, so pixels on target do matter for far drones; using more of them needs a CNN trained at that scale.


## Is "99:1" really 99:1? (calibration check)

The evidence S adds up the window classifier's log-odds, so the alarm thresholds only mean "9:1" and "99:1" if those
log-odds are honest. Check: 5-fold cross-validation grouped by clip on the classifier's training data (Halmstad
visible and IR, CDnet development; 10563 one-second windows), out-of-fold predictions binned and compared
with the empirical log likelihood ratio in each bin (the classifier is trained class-balanced, so its log-odds
estimate a likelihood ratio). `scripts/eval/calibration_check.py`.

<p align="center"><img src="assets/calibration.png" width="420" alt="Reliability of the window classifier"></p>

| predicted log-odds bin | windows | mean predicted | empirical |
|---|---|---|---|
| -12 to -6 | 1830 | -7.47 | -6.93 |
| -6 to -4 | 1486 | -4.94 | -3.53 |
| -4 to -3 | 906 | -3.48 | -2.83 |
| -3 to -2 | 867 | -2.51 | -1.81 |
| -2 to -1 | 792 | -1.52 | -0.93 |
| -1 to +0 | 750 | -0.51 | -0.08 |
| +0 to +1 | 618 | +0.47 | +0.68 |
| +1 to +2 | 691 | +1.52 | +1.66 |
| +2 to +3 | 805 | +2.51 | +2.77 |
| +3 to +4 | 896 | +3.51 | +3.57 |
| +4 to +6 | 903 | +4.67 | +3.01 |

* Between −3 and +4 the classifier is honest to within about 0.7 (a factor of 2 in odds), slightly pessimistic.
* At the extremes it is overconfident (predicted +4.7 is really about +3.0; −4.9 is really −3.5). That is why each
  window's contribution is clipped to ±4 before it is added up.
* **End to end, one camera:** non-drone tracks whose evidence crossed ln 99 (the possible-drone bar):
  **18 of 1745 = 1.0%**, against Wald's nominal bound of 1/99 = 1.0%. Drone tracks crossing:
  229 of 510 (45%; many are far or short Halmstad clips). The observed crossing rate is numerically close to the
  nominal bound on this dataset. This does not establish calibrated posterior odds or a false-alarm guarantee at a
  new site: successive windows overlap, classifier scores are imperfectly calibrated, and target prevalence can
  differ. With several cameras the per-view log-odds are averaged, not added; that avoids summing correlated views
  but does not independently validate the multi-camera false-alarm rate.

## Classifier v3 (version 1.3): steadier motion features for far drones

Frame-to-frame speed and turn of a 3-pixel target are mostly position noise. v3 adds motion measured over a 0.4 s
baseline, path wiggle, and the same measures over a 3 s window. Halmstad was split by recording session; 20% of
the sessions were locked away before any run and scored once.

| | far, possible_drone | far, DRONE | medium, DRONE | false DRONE alarms |
|---|---|---|---|---|
| dev sessions, v2 -> v3 | 6/14 -> 8/14 | 4/14 -> 6/14 | 50/58 -> 52/58 | 3/444 -> 1/444 |
| locked sessions, v2 -> v3 | 5/11 -> 5/11 | 5/11 -> 5/11 | 8/10 -> 9/10 | 3/135 -> 2/135 |

CDnet held-out (same dumped tracks, both classifiers): pasted-drone tracks reaching DRONE 51/176 -> 61/176;
false DRONE alarms 0 -> 0 on 861 clutter tracks (possible_drone 3 -> 3).

## How long until it says "drone" (61 s clip, `examples/eth_long`)

With the library's default bars the 61 s clip reached WATCH at 26.0 s and DRONE at 31.5 s (replay of cached
detections), against 9 s and 12 s on the 15 s excerpt of the same flight. One cause was a bug: a camera that had lost
the object kept adding its last second of evidence every half second for as long as other cameras kept the track
(13 % of all scored windows on this clip, among them 8 s of a stale negative window). Fixed in `alarm.py`
(`test_a_camera_that_lost_the_object_adds_no_more_evidence`):

| | WATCH | possible drone | DRONE | after the first DRONE |
|---|---|---|---|---|
| 61 s clip, before | 26.0 s | 31.5 s | 31.5 s | falls back at 40 s, DRONE again at 47.5 s |
| 61 s clip, after | 21.0 s | 23.0 s | 26.5 s | stays DRONE to the end |
| 15 s clip, before | 9.0 s | 11.0 s | 12.0 s | |
| 15 s clip, after | 8.5 s | 10.5 s | 12.0 s | |

The rest is how the window classifier scores this drone, not a fault in the code. It is 3 to 8 pixels wide at
19 to 69 m. Mean window score by distance to the camera: +1.3 under 30 m, about +0.7 at 30 to 50 m, -0.7 at
50 to 60 m, -1.7 beyond 60 m. The strongest single input is whether the path bent in the last 3 s: a 3-pixel dot
flying straight, or hanging still at 50 m, scores as "not a drone". So the call comes when the drone turns or slows
within about 45 m of a camera. Starting the evidence from zero at every half second of the first 40 s: WATCH after
a median of 5 s, the 99:1 bar after a median of 11 s (quartiles 8.5 to 19 s). The 12 s of the short clip is on the
lucky side of that. The Halmstad and CDnet numbers above were made before the fix and could not be rerun here.

### Weighting each camera by what it can see (`AlarmConfig.weight_views_by_size`, off by default)

The half-second evidence is the plain mean of the cameras' window scores, so a camera that sees a 3-pixel dot at
60 m (mean score -1.7) cancels one that sees the drone at 25 m (+1.3). With the option on, each view counts by its
blob size: nothing at 3 px and below, fully at 7.5 px and above, linear between. One camera alone, and a track that
is tiny in every view, are unchanged. Replay of the cached detections, default bars:

| | WATCH | possible drone | DRONE |
|---|---|---|---|
| 61 s clip, off | 21.0 s | 23.0 s | 26.5 s |
| 61 s clip, on | 3.5 s | 4.5 s | 12.5 s |
| 15 s clip, off | 8.5 s | 10.5 s | 12.0 s |
| 15 s clip, on | 6.5 s | 10.0 s | 12.0 s |

From a random start on the 61 s clip the 99:1 bar is reached after a median of 8 s instead of 11 s. No single camera
and no camera pair gets worse except one WATCH that comes 0.5 s later. Why it is off: the weighting only changes
tracks that two cameras see at once, and neither clip has a bird or any other non-drone seen by two cameras, so its
effect on false alarms is unmeasured (Halmstad is single-camera and could not test it either). Most of the gain
hangs on the 3 px zero point: with 2 px the 99:1 bar comes at 19 s, with 4 px at 4 s. The 3 px is the docs' own
statement that a 3-pixel dot cannot be told from a bird; the 7.5 px is the Halmstad border between "far" and
"medium" for a 0.4 m drone through a 24 degree lens, both figures from memory of that paper, not checked.

## Path forecaster (`dronetrack/forecast.py`)

Three small networks predict the correction to a constant-velocity path from the last 3 s of a track, a fourth its
spread; trained on 2500 simulated flights (multirotor and fixed-wing, limits from data sheets), with separate
simulated sets for the spread and its calibration ([Datasets](datasets.md#data-behind-the-tracker-tail-the-path-forecaster-and-the-console)), `scripts/train_forecast.py`.
How it works: [How it works, section 8](how-it-works.md#8-where-will-it-be-next-the-path-forecaster-forecastpy).
3D position error in metres, mean / 90th percentile; "in 90" = share of the truth inside the 90 % region.

| | horizon | constant velocity | constant turn | forecaster | in 50 | in 90 |
|---|---|---|---|---|---|---|
| simulated flights, held out (600) | 2 s | 6.4 / 13.8 | 6.0 / 11.9 | 4.7 / 9.5 | 50 | 90 |
| | 5 s | 23.6 / 56.6 | 23.7 / 48.6 | 18.4 / 38.2 | 51 | 91 |
| | 10 s | 65.4 / 162.7 | 66.3 / 141.0 | 52.0 / 107.5 | 51 | 91 |
| real flight (ETH clip, RTK), exact positions | 2 s | 4.7 / 8.4 | 4.2 / 6.9 | 3.3 / 5.5 | 27 | 97 |
| | 5 s | 21.3 / 32.2 | 17.6 / 27.6 | 14.4 / 23.8 | 7 | 93 |
| | 10 s | 56.8 / 73.4 | 31.8 / 40.9 | 28.7 / 48.2 | 0 | 100 |
| real flight, 0.3 m noise added | 2 s | 4.9 / 8.8 | 4.6 / 7.2 | 4.4 / 7.7 | 29 | 91 |
| | 5 s | 21.4 / 32.8 | 18.8 / 31.0 | 17.7 / 28.6 | 13 | 90 |
| | 10 s | 57.2 / 73.8 | 31.5 / 46.9 | 38.3 / 58.5 | 29 | 100 |

A second, longer check: 61 s of the same real flight (`examples/eth_long`, cut after the forecaster was trained and
frozen), forecast made inside the operator console from the tracker's own output, compared with where the track was
later. Mean / 90th percentile error in metres, 500 to 570 moments per horizon (they overlap, so far fewer
independent ones):

| horizon | hand-set constant turn | forecaster |
|---|---|---|
| 1 s | 1.4 / 2.3 | 1.3 / 2.3 |
| 2 s | 4.4 / 7.3 | 3.7 / 6.4 |
| 3 s | 8.7 / 14.0 | 7.2 / 12.7 |
| 5 s | 19.0 / 29.9 | 16.3 / 28.9 |
| 8 s | 31.3 / 56.8 | 32.0 / 56.3 |
| 10 s | 36.2 / 70.5 | 40.7 / 67.9 |

Same picture as on the short clip: the forecaster is 14 to 17 % better up to 5 s, level at 8 s and worse at 10 s.
At 6 m/s the drone has flown 30 m after 5 s, so both are off by half the distance flown: on this flight nothing
beyond about 3 s is a position, only a region. The console draws it that way.

On the same 61 s the console raised one alert, for the drone, and none for anything else (two one-camera tracks
stayed grey marks). The drone starts inside the restricted zone; after it leaves, the warning for its next entry
came 4 s before it crossed the edge.

The real flight was never used for training or for choosing anything, and was looked at once. It is one 15 s
flight, mostly one steady turn, where constant turn is close to ideal: the forecaster is better up to 8 s and worse
at 10 s once noise is added. Its 50 % region is too tight on this flight, its 90 % region holds. That is 3 to 5
independent samples at the long horizons; nothing is known about fixed-wing, hover or 15 to 20 s on real data.

### Retrained with real flights (28.11.)

The shipped weights are now trained on the simulated flights plus three recorded ones (ETH datasets 1, 3 and 4, RTK
tracks, 22 minutes of flying after cleaning; `examples/eth_tracks`, `dronetrack/forecast.py::load_rtk`). Dataset 2,
which both test clips are cut from, was not read until the recipe was fixed. How much real data to mix in was first
chosen on held-out flights (train on two, check on the third): 40 passes over each real flight gave the lowest
error there. That model was not shipped, because a probe showed what it had learned: a drone flying straight at
6 m/s was predicted only 30 m ahead after 10 s (constant speed: 60 m). The three flights stay inside one field about
100 m across and turn back, and the validation flights, from the same field, reward that. It is knowledge about the
site, not about drones, and in the console it called a drone on a straight run at a zone INBOUND 4 s before entry
instead of 8 s. The shipped model uses 10 passes, the largest share whose straight-flight forecast stays where the
simulation-only one was (44 m after 10 s against 46 m).

61 s clip, RTK positions with 0.3 m noise added, mean error in metres (share of the truth inside the 50 % region):

| horizon | constant turn | simulation only | shipped (10 passes) | 40 passes, not shipped |
|---|---|---|---|---|
| 2 s | 4.9 | 4.4 (37 %) | 4.3 (51 %) | 3.8 (49 %) |
| 5 s | 19.9 | 18.1 (22 %) | 17.6 (55 %) | 15.5 (48 %) |
| 10 s | 38.4 | 42.8 (21 %) | 41.0 (60 %) | 34.6 (61 %) |
| 20 s | 50.9 | 54.2 (74 %) | 47.5 (99 %) | 31.7 (99 %) |

So the honest gain of the shipped model is small in the mean (2 to 5 %, more beyond 10 s) and large in the spread:
the 50 % region, which held the truth only 20 to 40 % of the time, now holds it 50 to 60 % of the time up to 10 s
(and is too wide beyond). Inside the console on the same clip: 3.5 m at 2 s, 15.9 m at 5 s, 39.3 m at 10 s. With
1 m of position noise constant turn is still better from 8 s on. The 40-pass column shows what data from the place
itself buys; it would be the right model for a site that has recorded its own traffic. This table is a second look
at dataset 2 (the first was the 40-pass model), which is one more than a clean test allows. All four ETH flights are
one hexacopter over one field: nothing here says how the model does on another airframe, a fixed-wing or a drone in
transit.

### A longer memory was tried and does not help (28.11.)

The forecaster reads the last 3 s of a track. 26 features over the last 10 to 15 s were added (turn rate over 2.4, 5
and 10 s from a robust fit, how long the present turn has lasted, speed against its 10 s mean, a best-fit circle,
straightness) and judged on the held-out real flights: 0.6 % worse on both, 0.3 % better on simulated flights, all
inside what another random start changes (about 1 %). Tracks whose turn had already lasted 4 s improved 3 to 6 %,
but they are 7 to 10 % of all moments. One of the two fold models also shortened a long straight leg (40.5 m
instead of 43 m after 10 s at 6 m/s). Not shipped; the code is there behind `train(long=True)`. Also tried and worse:
predicting the correction to constant turn instead of constant velocity (3 to 5 % worse).

What the attempt did show is why constant turn wins on steady turns from 8 s on. A clean 12 s orbit of 25 m radius
is forecast with 50 m error at 10 s, which is the circle's diameter: the network answers with the average of
"keeps turning" and "leaves the turn", and that average lies inside the circle where the drone never is.

### Several futures instead of their average: tried, not shipped (28.11.)

A version with five possible futures and a probability for each was built (`train(modes=4)`: constant turn as one
fixed option, four learned ones, trained so that the closest one is rewarded). Judged on the held-out real flights:

| at 5 s, held-out flight | constant turn | current (one average) | most likely future | best of the five |
|---|---|---|---|---|
| dataset 3 | 23.5 m | 17.9 m | 18.7 to 19.3 m | 13.0 m |
| dataset 4 | 27.8 m | 21.6 m | 23.6 m | 15.3 m |

The set of futures is good: one of the five is about a third closer than the average. But the model cannot say
which one. Its most likely future is 2 to 13 % worse than the plain average, on both real flights and on simulated
ones; its probabilities are honest only up to about 0.3; on a steady orbit it still does not pick "keeps turning";
and the model trained on all data forecast a straight flyer too short (35 m after 10 s at 6 m/s). Not shipped; the
code is behind the switch, the shipped weights are unchanged.

The reason is in the flights themselves. In the three recorded flights a turn lasts 2.6 to 3.5 s in the median, and
one second into a turn only about one in ten is still turning 5 s later. Three seconds of track do not say whether
this turn is one of those. When several futures are about equally likely, their average is the best single
answer there is. This is the third attempt that ends here (more real data in the mix, a longer memory, several
futures): what limits the forecast beyond about 3 s is the drone's freedom to change its mind, not the model.
What would move it is knowledge the track does not contain: where the drone is probably going (the site's
assets), or what it is (a waypoint mission flies differently from a hand-flown one).

## Turret decoy test

A copy of the target (a look-alike decoy) is pasted into the 30 held-out Anti-UAV clips and flies around.

| turret | clips kept | clips pulled onto the decoy |
|---|---|---|
| CSRT + motion re-seed | 18/30 | 7/30 |
| + deep checker, no distance gate | 16/30 | 24/30 |
| + deep checker, distance gate | 17/30 | 24/30 |

The checker cannot tell the target from a look-alike, and the gate does not stop the jump. So the checker is off by
default and is only for scenes without other flying objects nearby until a cue from the fixed cameras (the 3D
track projected into the turret) is used to choose between candidates.

## EDTH 2026 Challenge 1 tracking sequences (unseen data, one camera each)

`scripts/eval/cuas_c1_eval.py /path/to/challenge-1-cuas-tracking --modes fixed,hires`. The organisers' data is not
in this repo. Only seq 1-4 have public labels; they were looked at while developing the changes below, so they are
development data, not a held-out test. Point scoring: a labelled box counts as found if a shown track's point lies
in the box grown by half its longer edge (at least 10 px). Organiser scorer: IoU 0.5 on MOT boxes made from our own
blob sizes. Starter kit = RF-DETR Nano, 1 epoch on the organisers' train split.

| seq | object | run 0 (library 1.6.1, frozen) | now, default | now, `hires=True, tentative=True` |
|---|---|---|---|---|
| 1 | helicopter ~210 px, hand-held | 4 % | 0 % | 11 % |
| 2 | airplane ~30 px, hand-held | 0 % | 0 % | 0 % |
| 3 | drone 6-11 px over a tree line, dust | 0 % | 0 % | 19 %, 1.35 false tracks/frame |
| 4 | drone ~7 px in sky, slight camera motion | 0 % | 40 %, IDF1 0.46 | 73 %, IDF1 0.77, 0 ID switches, 0.17 false/frame |

| organiser scorer (seq 1-4) | MOTA | IDF1 | track continuity |
|---|---|---|---|
| starter kit | -0.013 | 0.248 | 0.432 |
| run 0 | -0.297 | 0 | 0 |
| now, default | -0.130 | 0.101 | 0.055 |
| now, hires + tentative | -0.485 | 0.151 | 0.115 |

What changed (ETH table above unchanged with defaults; tests green):
* the detector notices a moving camera by itself (RANSAC fit to sparse flow) and switches to the moving-camera
  mode, and back; `Pipeline.camera_modes()` reports it. seq 4 drone candidates at 480 px: 33 -> 78 of 150.
* the commissioned skyline is not applied while a camera moves (it hid the seq 4 drone as "background").
* contrast kernel capped at 15 px: small / upscaled video was 4x slower for nothing (seq 2: 99 -> 25 ms/frame).
* `hires=True` (experimental, off by default): extra candidates from full-resolution pooled maps with a zoomed CNN
  look; candidates the normal path finds keep their normal score. seq 3: 0 -> 75, seq 4: 78 -> 133 of 150 after the CNN.
* `tentative=True`: young 2D tracks shown before confirmation (display only).

### Image-plane tracker tail

`dronetrack/mot2d.py`, run by `scripts/eval/cuas_c1_mot2d.py /path/to/challenge-1-cuas-tracking [--hires]`. It adds
what the starter kit has and the 3D tracker lacks for one uncalibrated camera: a plain 2D tracker over the per-frame
detections, in a camera-stabilised frame, that reports a track from its first detection (back-filled, gaps
interpolated, boxes from `object_box`). How it works and why: [How it works, section 7](how-it-works.md#7-recorded-clips-from-one-camera-the-image-plane-tracker-tail-mot2dpy-boxespy).

A track is written if the pipeline itself showed an object on it for at least 1 s (`--select confirmed`, the first
version). The current default, `--select moving`, also writes large objects whose box content moves against the ring
around it above the skyline, cut to the stretch where that holds.

| organiser scorer (seq 1-4) | MOTA | IDF1 | track continuity |
|---|---|---|---|
| starter kit | -0.013 | 0.248 | 0.432 |
| mot2d, default | 0.123 | 0.338 | 0.195 |
| mot2d, `--hires` | 0.113 | 0.372 | 0.228 |
| first version (`--select confirmed`), default | 0.096 | 0.276 | 0.150 |
| first version (`--select confirmed`), `--hires` | 0.153 | 0.336 | 0.187 |

Per clip, scored one at a time with the organisers' scorer (the other clips left empty):

| seq | object | default: MOTA / IDF1 / continuity | `--hires`: MOTA / IDF1 / continuity |
|---|---|---|---|
| 1 | helicopter, hand-held | 0.093 / 0.284 / 0.18 | -0.14 / 0.226 / 0.167 |
| 2 | airplane, hand-held | nothing written | nothing written |
| 3 | drone over a tree line, dust | nothing written | nothing written |
| 4 | drone in sky | 0.333 / 0.643 / 0.60 | 0.533 / 0.762 / 0.747 |

How to read this:

* MOTA and IDF1 are above the starter kit. Track continuity is still about half the starter kit's (0.195 and 0.228
  against 0.432).
* The gain over the first version is one clip. The first version wrote seq 4 only. The rule for large moving objects
  adds one track on seq 1 (the helicopter clip) and nothing anywhere else. Seq 4 is unchanged.
* With `--hires` the helicopter track costs MOTA (seq 1 scores -0.14, the total falls from 0.153 to 0.113) while IDF1
  and continuity rise. Box quality on the helicopter is a known weak point ([Limits](limits.md#one-hand-held-camera-what-the-tracker-tail-cannot-do)).
* Seq 2 and 3 score 0. The pipeline never confirms the airplane or the dust-level drone for a second, and neither
  passes the rule for large objects.
* Writing every track instead (`--select all`) gave continuity 0.48, above the starter kit, but MOTA -4.4 with 10 to
  20 clutter tracks per clip (measured with the first version).

Chosen while looking at seq 1-4: the 1 s confirmation, 0.1 s centre smoothing, 3 px minimum box, the 75 % share
for using the grown box. The rule for large moving objects was developed on seq 1 and 3, then run on seq 2 and 4,
then checked by eye on seq 5-8. Not swept: the 1 s of moving content, the half-pixel floor and the 15 px window in
`boxes.box_motion`. So these are development numbers. Seq 5-8 have no public labels; tracks are written for them
and nothing is known about their score.

Tried and removed (details in [How it works](how-it-works.md#7-recorded-clips-from-one-camera-the-image-plane-tracker-tail-mot2dpy-boxespy)):
a path rule for point targets, which found the seq 3 drone but wrote parallax clutter on seq 4 with `--hires`
(MOTA 0.53 → -1.05; limited to open sky -0.22); the camera shift as the reference for boxes with nothing around
them (power lines on seq 6); dropping the skyline condition (the operator's own gun barrel on seq 7).

Offline export with back-fill (`scripts/eval/cuas_c1_mot_export.py`: only tracks the tracker confirmed, each
back-filled to its first detection, blob-size boxes of at least 6 px; parameters fixed before one scorer run):
default MOTA -0.215, IDF1 0.054, continuity 0.030; hires -0.613 / 0.087 / 0.068. Lower than the live tracks above,
because confirmed tracks that the console hides (terrain, background) count as false positives there.

Gates that were missed and are left as they are: seq 4 at 480 px reached 78 of the 80 asked; first shown frame 41
(asked: 15), because early frames have the drone in only about half of them; seq 3 false tracks stay high (ground dust).
