# ETH long clip (4 cameras, 60.7 s, annotated)

A longer excerpt of dataset 2 of the ETH multi-camera drone tracking dataset, in the same format as `examples/eth_clip`:
J. Li, J. Murray, D. Ismaili, K. Schindler, C. Albl, *Reconstruction of 3D flight trajectories from ad-hoc camera
networks*, IROS 2020, [github.com/CenekAlbl/drone-tracking-datasets](https://github.com/CenekAlbl/drone-tracking-datasets).
Licence: CC BY-NC-SA 4.0 (attribution, non-commercial, share alike). This excerpt keeps that licence.

It contains the 15 s of `examples/eth_clip` (they are 7.0 s to 22.0 s here) plus 7 s before and 39 s after. The whole
window lies in the second half of each of the four videos, the half that was not used to train the detector CNN.

| File | What is in it |
|---|---|
| `cam0.mp4` … `cam3.mp4` | the four cameras, scaled to 960×540 (frame rates differ per camera: 25–50 fps) |
| `camN_frames.csv` | one row per video frame: frame number, time in seconds from the clip start (already synchronised across cameras), and the drone's position in that image from RTK GPS (empty when it is out of view) |
| `drone_truth.csv` | the drone's 3D position (metres) over time, from RTK GPS |
| `cameras.json` | the same calibration as `examples/eth_clip/cameras.json`: intrinsics `K` (for the 960×540 frames), lens distortion, rotation `R`, position `C`, and `ground_z` |

Run it like the short clip, with the other folder:

```python
import json, numpy as np, dronetrack as dt
d = json.load(open('examples/eth_long/cameras.json'))
cams = [dt.Camera(c['id'], np.array(c['K']), np.array(c['R']), np.array(c['C']), c['width'], c['height'], dist=c['dist'])
        for c in d['cameras']]
pipe = dt.Pipeline(cams, ground_z=d['ground_z'])
```

## What happens in it

The drone is in the picture of cameras 2 and 3 the whole time, of camera 1 for 76% and of camera 0 for 63% of the
clip (three cameras 61% of the time, all four 39%). It flies laps at about 10 m above the ground at 3 to 7 m/s,
slows down from about 51 s and hovers about 6 m above the ground from 53 s to the end. There is no moment in the recording where
it enters from outside all pictures, so the clip cannot start before one.

## How it was cut

| Camera | Original frames (1-based, as in `detections/camN.txt`) | Frames here | Time of original frame F in this clip |
|---|---|---|---|
| cam0 | 2229 to 4048 of 4377 | 1820 | 7.00793 + (F - 2439) / 29.97003 |
| cam1 | 2933 to 4745 of 4749 | 1813 | 7.01480 + (F - 3142) / 29.86483 |
| cam2 | 5041 to 8075 of 8688 | 3035 | 7.01 + (F - 5391) / 50 |
| cam3 | 2180 to 3696 of 4332 | 1517 | 7.02 + (F - 2355) / 25 |

* Time: the frame offsets were found by matching the drone positions in the short clip's `camN_frames.csv` against the
  dataset's hand labels, and for cameras 0 and 3 also by comparing the pictures. The frame rates are the ones the
  short clip's csv files use. The end of the window is the end of the camera 1 video.
* World frame: `rtk.txt` is already in the frame of `cameras.json`. It has 5 positions per second, and row k (from 0)
  belongs to time k / 5 - 233 s here. A rigid fit on the 15 s overlap gave the identity within 2 mm. `drone_truth.csv`
  is `rtk.txt` interpolated linearly at the frame times, as in the short clip.
* Video: every original frame of the window, scaled to 960×540 (area averaging), H.264 at crf 18.

## What was checked

RTK truth projected with `cameras.json` at the csv times, against the dataset's hand-labelled drone positions
(scaled to 960×540), over this window:

| Camera | Labelled frames | Median error | 90th percentile |
|---|---|---|---|
| cam0 | 989 of 1820 | 1.25 px | 5.37 px |
| cam1 | 1351 of 1813 | 0.98 px | 3.57 px |
| cam2 | 3035 of 3035 | 1.57 px | 5.57 px |
| cam3 | 1517 of 1517 | 1.25 px | 4.34 px |

Over the whole recording (146 to 174 s per camera) the medians are 0.6 to 1.0 px, so the calibration holds outside the
short clip. The error is larger where the drone is fast (median about 2 px above 5 m/s, under 1 px below 2 m/s).
A time shift fitted per camera stays under half a frame (at most 14 ms).

The csv rows and truth rows of the short clip are reproduced exactly (to the rounding of the files), and each video
reads back with as many frames as its csv has rows.

`Pipeline` with default settings, all frames in time order, checked every 0.1 s: the drone has a track from 0.5 s
to the end (99% of the clip) under one ID, median error 0.13 m (90th percentile 0.36 m), WATCH at 26.5 s, DRONE at
32.5 s. Two other tracks appear and neither gets past `background_clutter`.

## Known oddity in the short clip

In `examples/eth_clip` the pictures of camera 1 are one frame (33 ms) earlier than their csv rows say. That is
corrected here, so camera 1 of this clip is shifted by one frame against the short clip; the other three match it frame for frame.
