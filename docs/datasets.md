# Datasets

[← Back to the README](../README.md) · See also: [References](references.md) · [Results](results.md)

None of these datasets are included in the repository (only the preview animations in `docs/assets` and the clip in
`examples/eth_clip`, both made from ETH footage). The model files in `dronetrack/models` were trained on some of them; check each licence before commercial
use. Every dataset was split into a part we could learn and tune on and a part we only tested on, fixed before the
first run.

| Dataset | Link | What it is | How we used it | Licence (as published) |
|---|---|---|---|---|
| ETH multi-camera drone tracking (Li et al., 2020) | [github.com/CenekAlbl/drone-tracking-datasets](https://github.com/CenekAlbl/drone-tracking-datasets) | 5 real flights, 4–7 consumer cameras, RTK ground truth | CNN training on the first half of each of the four dataset-2 videos; all 3D accuracy and ID tests on the second half and on dataset 5; `examples/eth_clip` is from the second half | CC BY-NC-SA 4.0 |
| Halmstad drone detection (Svanström et al., 2021) | [github.com/DroneDetectionThesis/Drone-detection-dataset](https://github.com/DroneDetectionThesis/Drone-detection-dataset) | 650 ten-second clips, visible and infrared: drones, birds, planes, helicopters, close / medium / distant | CNN training on 2 of every 3 visible clips (chosen by index, not by session, so the CNN saw some clips of the later locked-away sessions); classifier cross-validated by clip; for classifier v3, 20% of the recording sessions locked away and scored once | see the dataset page |
| CDnet 2014 | [changedetection.net](http://changedetection.net) | Outdoor scenes: people, cars, trees, water, snow, night | Hard negatives from the development categories; false-alarm tests on the held-out categories, with synthetic drones pasted in for recall | see the dataset page |
| NPS-Drones | [engineering.purdue.edu/~bouman/UAV_Dataset](https://engineering.purdue.edu/~bouman/UAV_Dataset/) | 50 clips with 1–5 drones, filmed from an aircraft | ID test (association only); moving-camera limits | BSD 3-Clause |
| Anti-UAV (Jiang et al.) | [github.com/ZhaoJ9014/Anti-UAV](https://github.com/ZhaoJ9014/Anti-UAV) | Infrared clips from a camera that follows the drone | Turret tests (clips 1–15 development, 16–45 test) | see the repository |
| FBD-SV-2024 (Sun et al.) | [figshare 27377595](https://figshare.com/articles/dataset/FBD-SV-2024/27377595) | 483 surveillance clips of real flying birds | Planned bird false-alarm test (not run yet) | see the figshare page |

## Data behind the tracker tail, the path forecaster and the console

Three later parts were built on other data than the table above: the image-plane tracker tail
(`dronetrack/mot2d.py`), the path forecaster (`dronetrack/forecast.py`) and the alert rules of the operator console
(a separate application, not in this repository). None of this data is in the repository except the bundled ETH clip. For each set the table says what
it was used for and what it was not used for, because the second column decides how far a number can be trusted.

| Data | What it is | Used for | Not used for | Licence |
|---|---|---|---|---|
| EDTH 2026 Challenge 1 pack, `tracking_eval/seq_0001` to `seq_0004` | Four short clips from one camera each, with public labels, 522 boxes in all: a helicopter of about 211×110 px (hand-held), an airplane of about 32×24 px (hand-held), a 10 px drone over a tree line with dust, a 7 px drone in the sky | Developing and scoring the tracker tail. Four settings were chosen while looking at these clips (1 s confirmation, 0.1 s centre smoothing, 3 px minimum box, the 75 % share for the grown box); the rule for large moving objects was developed on seq 1 and 3 and then run on seq 2 and 4 | A test. They are the only labelled clips, so every number on them is a development number. No detector or CNN in the shipped defaults was trained on them | Organisers' data. The terms for use beyond the hackathon were not checked |
| Same pack, `seq_0005` to `seq_0008` | Four more clips, no public labels | Tracks are written for them (those files are the submission). The output was looked at by eye, which is how two bad rules were caught (power lines on seq 6, the operator's own gun barrel on seq 7) | Any score. Nothing can be measured without labels | as above |
| Same pack, train split | Clips with COCO annotations | At hand for size priors. Earlier rounds used it for two experiments that are not defaults: the aircraft-type classifier that failed ([Limits](limits.md#aircraft-type-is-not-classified)) and an experimental CNN (variant A, weights not published), which was fine-tuned on seq 1 to 4, so its numbers on those clips are in-sample | Training anything that ships as a default | as above |
| The organisers' starter kit | RF-DETR Nano detector with an IoU / Hungarian tracker | The baseline every Challenge 1 number is compared with: MOTA -0.013, IDF1 0.248, track continuity 0.432 on seq 1 to 4 | It was not retrained or tuned here. The laptop this was done on has no GPU and under 1 GB of free disk | see the starter kit |
| Simulated flights (`dronetrack.forecast.simulate_flight`) | Multirotor and fixed-wing flights from our own simulator, 30 % fixed-wing, then seen the way a tracker reports them (position noise of 0.1 to 1.5 m, lag from smoothing, gaps). The limits come from data sheets and standards, cited in the comments at the top of `dronetrack/forecast.py` | All training of the path forecaster: 2500 flights for the three mean networks, 1250 more for the spread network, 625 more for calibrating the spread and the 50 % and 90 % regions, 625 more (histories under 1 s) for the fallback spread. 600 flights with another seed are the held-out simulated test | Nothing in the simulator is fitted to a recorded flight. It has seen no real pilot | ours, no third-party content |
| ETH datasets 1, 3, 4, RTK tracks only, `examples/eth_tracks` | GPS tracks of three other flights of the same hexacopter (5 Hz; 350, 577 and 413 s of flying after jumps, holes and standing time were removed). Downloaded 28.11. | Training the path forecaster, together with the simulated flights; choosing the mix by leave-one-flight-out | Nothing else. No video of these flights was downloaded | CC BY-NC-SA 4.0 |
| Longer ETH excerpt, `examples/eth_long` | 61 s of the same dataset-2 flight, 4 cameras, RTK truth; the 15 s clip is seconds 7 to 22 of it. Cut on 28.11. from the public dataset; calibration and timing checked by reprojection against the dataset's hand labels (median 1.0 to 1.6 px) | A second test of the path forecaster and of the console's alerts, after both were frozen. Default clip of the console | Training or choosing anything. It lies in the half of the recording the detector CNN was not trained on | CC BY-NC-SA 4.0 (ETH dataset 2) |
| Bundled ETH flight, `examples/eth_clip/drone_truth.csv` | RTK ground truth of one real flight, 15 s | The one real test of the path forecaster, looked at once. Also the only flight the console's alert rules and its fast alarm bar were checked on | Training the forecaster, or choosing any of its settings. It is one flight, mostly one steady turn | CC BY-NC-SA 4.0 (ETH dataset 2) |

**Why the forecaster is trained mostly on simulated flights.** A simulator with published limits is the only way to
get thousands of flights with known futures. The first version had nothing else and had never seen a real pilot.
Since 28.11. three recorded flights are mixed in (the row above), with a small share on purpose: all three are one
hexacopter over one field, and a larger share taught the model that field instead of how drones fly ([Limits](limits.md#the-path-forecaster-has-seen-one-airframe-over-one-field)).

**Real trajectory data that would be the next step.** Not used so far, and their licences were not checked: the PX4
Flight Review public logs, ALFA, the full ETH drone tracking datasets (all five flights instead of one 15 s clip),
UZH-FPV, Blackbird and MMAUD. Training or at least testing on some of these would show what the simulator misses.

## Synthetic test data

The synthetic data in `dronetrack/data/` comes from `scripts/make_synthetic_data.py` and our simulator. No third-party content is
in it.
