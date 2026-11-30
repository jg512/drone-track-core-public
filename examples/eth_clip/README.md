# ETH test clip (4 cameras, 15 s, annotated)

A short excerpt of dataset 2 of the ETH multi-camera drone tracking dataset:
J. Li, J. Murray, D. Ismaili, K. Schindler, C. Albl, *Reconstruction of 3D flight trajectories from ad-hoc camera
networks*, IROS 2020, [github.com/CenekAlbl/drone-tracking-datasets](https://github.com/CenekAlbl/drone-tracking-datasets).
Licence: CC BY-NC-SA 4.0 (attribution, non-commercial, share alike). This excerpt keeps that licence.

This part of the flight was not used to train anything in `dronetrack`.

| File | What is in it |
|---|---|
| `cam0.mp4` … `cam3.mp4` | the four cameras, scaled to 960×540 (frame rates differ per camera: 25–50 fps) |
| `camN_frames.csv` | one row per video frame: frame number, time in seconds from the clip start (already synchronised across cameras), and the drone's position in that image from RTK GPS (empty when it is out of view) |
| `drone_truth.csv` | the drone's 3D position (metres) over time, from RTK GPS |
| `cameras.json` | intrinsics `K` (for the 960×540 frames), lens distortion, rotation `R`, position `C`, and `ground_z`, the height of the ground |

Run it: `notebooks/06_end_to_end_pipeline.ipynb`, or

```python
import json, numpy as np, dronetrack as dt
d = json.load(open('examples/eth_clip/cameras.json'))
cams = [dt.Camera(c['id'], np.array(c['K']), np.array(c['R']), np.array(c['C']), c['width'], c['height'], dist=c['dist'])
        for c in d['cameras']]
pipe = dt.Pipeline(cams, ground_z=d['ground_z'])
```

On this clip `Pipeline` with default settings has the drone within 2 m in 100% of the checked moments, median error
0.13 m (half-resolution video).
