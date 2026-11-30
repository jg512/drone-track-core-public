# What it costs

[← Back to the README](../README.md) · See also: [Limits](limits.md)

Short version: about **US$300–435 in hardware** for a site with four cameras, about 20–35 W of power for the whole site, no cloud, no
subscription, no GPU. The catch: it ran on a Raspberry Pi 4 (2 GB) with four cameras at EDTH Berlin, but nothing was
logged there. The computing numbers below are measured on a laptop-class CPU and projected to the Pi.

## Hardware for one site with four cameras

Prices are retail list prices in US dollars as of November 2026. Raspberry Pi prices went up several times in 2026
because of memory costs, so check before you buy.

| Part | Example | Price (USD) |
|---|---|---|
| Computer | Raspberry Pi 4, 2 GB (list price since 1 October 2026) | 67.50 |
| 4 cameras | outdoor PoE IP cameras with an RTSP stream and a low-resolution sub-stream, e.g. 4–5 MP models from Anpviz or Reolink | 4 × 36–55 = 144–220 |
| Network and power for the cameras | 5-port gigabit switch with 4 PoE+ ports (TP-Link TL-SG1005P) | 47–57 |
| Small parts | Pi power supply, microSD card, case, network cables, mounts | 40–80 |
| **Total** | | **about 300–435** |

Sources: [Raspberry Pi price rise of October 2026](https://www.omgubuntu.co.uk/2026/10/raspberry-pi-2gb-costs-how-much-now),
[PoE camera prices](https://www.walmart.com/c/kp/poe-security-camera), [TP-Link TL-SG1005P](https://www.staples.ca/products/2860803-en-tp-link-5-port-gigabit-desktop-switch-with-4-port-poe-tl-sg1005p).

Notes:
* **Why IP cameras?** A Raspberry Pi has one camera connector, so four cameras means network cameras. Most cheap IP
  cameras send a second, small video stream (around 640 px wide). Use that one: the detector works at 480 px anyway,
  and decoding four small streams is much cheaper than four 4 MP streams.
* **Reusing existing cameras.** Many sites already have security cameras. If they deliver RTSP, the only new hardware
  is the computer: under US$100.
* **One camera only** (directions, no distances): a Raspberry Pi 4 and a Camera Module 3 (US$25–33) are enough.
* **Camera placement matters more than camera quality.** Two cameras 20–50 m apart, looking at the same airspace from
  different sides, give distance and height. Four on one pole do not.

## Running costs

* **Power.** A Raspberry Pi 4 draws about 2.7 W idle and 6.4 W with all four cores busy
  ([measurements](https://pidramble.com/node/27)). Each PoE camera adds a few watts. A whole four-camera site stays
  around 20–35 W, roughly 175–300 kWh a year (US$50–90 at US$0.30 per kWh; our estimate).
* **No cloud, no licences.** Everything runs on the device. The code is Apache-2.0.
* **Maintenance.** Recalibrate a camera if it is moved; check the skyline estimate after big changes to the view.

## Computing load

Measured on one x86 CPU thread (not a Pi), per camera frame:

| Step | Time |
|---|---|
| Detector (motion × contrast + CNN) at 480 px | 5–11 ms per camera frame (about 9 ms on the ETH clip) |
| 3D tracker, all cameras together | well under 1 ms per camera frame on average |
| Alarm stack (classifier, evidence, physics rules) | about 45 ms per call, run twice per second |
| Optional YOLOv8n check at 416 px (turret only, not default) | 35–47 ms per call |

Measured on one pinned laptop-class core (November 2026, `taskset -c 0`), whole pipeline per camera frame:

| input | median | 95th percentile |
|---|---|---|
| ETH clip, 960x540, 4 cameras | 9.2 ms | 13.6 ms |
| 1920x1080, one camera, default | 13.3 ms | 16.5 ms |
| 1920x1080, one camera, `hires=True` (experimental) | 29.5 ms | 38.3 ms |
| for comparison: organisers' RF-DETR Nano 384 (EDTH starter kit, untrained export; speed does not depend on the weights) | 324 ms | 340 ms |

Memory while streaming: 94 MB after imports, 293 MB for the 4-camera clip, 374 MB with one more 1080p `hires` camera
(RF-DETR Nano: 568 MB). The starter kit's own figure of 40 ms is multi-threaded on unknown hardware; its accuracy on
our data was not measured (its pretrained weights could not be downloaded here), so this is a cost comparison only.

**Frame rate.** The motion stage and the CNN look at frames t, t-L, t-2L. Since November 2026 L follows the
camera's measured frame rate (L = 2 at 22 fps and more, L = 1 at 12-22 fps; below 12 fps `camera_modes()` reports
`rate_ok: false`). Fed at 15 fps, the ETH clip's 4 cameras reach DRONE at 11.9 s (12.2 s at full rate), 1 ID,
0.13 m; but cam 2 alone, at 50 fps the best single camera, no longer reaches DRONE (WATCH and possible drone 12.5 s).
Below 12 fps nothing works (10 fps: no level on 4 cameras).

**Budget rule** used for the projection: sum over cameras of (95th-percentile ms per frame on one x86 core x frames per
second) at most 500 ms per second, i.e. about 1.9 Pi 4 cores at 3.75x slower, leaving two cores for decoding, fusion,
the console and the system. With 13.9 ms per frame that gives **a Raspberry Pi 4 for two cameras at 15 fps or one at
30 fps**; four cameras need a Raspberry Pi 5 or two Pi 4s. Projected, not measured on a Pi; this is the most important
number still to measure; see [Limits](limits.md).

**Raspberry Pi 2: not shown to work.** A low-end profile (320 px, 15 fps, at most 15 candidates per frame) still
reaches DRONE on the ETH clip (cam 2 alone at 8.7 s; 4 cameras at 14.6 s, 0.13 m). On one pinned x86 core it costs
4.3 ms per frame on average including the alarm stage, detector 4.1 ms median / 5.2 ms p95, tracker 0.8 / 1.2 ms; the
alarm stage runs every 0.5 s (17 ms per second in total, single calls up to 36 ms). At an assumed Pi 2 core 10-15x
slower than x86 (not measured) the average is 43-65 ms against the 66 ms a 15 fps camera allows: zero margin at the
pessimistic end, and the alarm calls would add up to about half a second of latency that a small frame buffer has to
absorb. Moving the alarm to a second thread does not help in Python (5.7 ms per frame instead of 4.3); a second
process would. Whether ONNX Runtime installs on a 32-bit Pi 2 was not checked. So: one camera per Pi 2 at best,
projected with no margin; it can only be confirmed on the hardware. Recommended minimum: a Pi 4.
One smaller profile was tried once (256 px, 15 fps, 15 candidates): DRONE still reached (cam 2 alone 14.7 s; 4 cameras
14.6 s, 1 ID, 0.15 m) and the detector costs 2.9 ms median / 4.3 ms p95, missing the 4.0 ms p95 asked for a 25 % Pi 2
margin; not shipped as a preset.

Memory: the models are small (the CNN is 140 KB, the classifiers about 1 MB). The whole Python process for four
cameras peaked at about 300 MB, most of it Python, NumPy and OpenCV themselves. A 2 GB Pi is comfortable; 1 GB is
probably enough but untested.

## Compared with other options

* **A small deep detector on every frame** (YOLO nano) does not fit four cameras on a Pi 4 without an accelerator
  board; see [Results](results.md#optional-deep-checker-version-12).
* **Radar and radio-frequency drone detectors** see further and work in the dark, and are the primary sensor in
  commercial systems. They are also in a different price class. `dronetrack` is meant as the low-cost layer: early
  warning with ordinary cameras, where nothing else is affordable, or as a camera confirmation next to other sensors.


## One process per camera (`dronetrack.runner`)
`MultiProcessRunner` runs each camera's pixel work (`Pipeline.camera_side`: detector, sway compensation, skyline)
in its own process and the tracker and alarms (`Pipeline.fuse`) in the parent; only small dicts cross processes.
Replay of the ETH clip through it is identical to `Pipeline.process` at every step (2023 of 2023; tested).
Live mode on the 4-camera clip played at its own rate, measured on a 2-core x86 sandbox (so the cameras compete for
cores and these are upper bounds):

| feed | dropped results | CPU per camera process | fusion process | 4-camera levels |
|---|---|---|---|---|
| own rate (25-50 fps) | 8 / 186 / 19 / 124 | 404-440 ms/s | 286 ms/s | none beyond unconfirmed (falls behind) |
| 15 fps | 0 | 284-367 ms/s (decoding every frame included) | 177 ms/s | WATCH 9.0 s, DRONE 11.1 s |

At the assumed 3.75x, a Pi 4 core is about 267 x86 ms/s, so at 15 fps each camera process needs roughly 1.1-1.4
Pi 4 cores and fusion about 0.7: four cameras at 480 px still need more than one Pi 4; two cameras fit. Not measured
on a Pi.
