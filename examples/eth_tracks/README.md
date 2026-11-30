# ETH flight tracks (training data for the path forecaster)

RTK GPS tracks of three real drone flights (a hexacopter), from datasets 1, 3 and 4 of the ETH multi-camera drone
tracking dataset: J. Li, J. Murray, D. Ismaili, K. Schindler, C. Albl, *Reconstruction of 3D flight trajectories
from ad-hoc camera networks*, IROS 2020,
[github.com/CenekAlbl/drone-tracking-datasets](https://github.com/CenekAlbl/drone-tracking-datasets)
(`datasetN/trajectory/rtk.txt`, unchanged). Licence: CC BY-NC-SA 4.0 (attribution, non-commercial, share alike).
These copies keep that licence.

| File | Rows | What is in it |
|---|---|---|
| `dataset1_rtk.txt` | 3290 | x y z in metres, 5 Hz; a short, slow flight (about 6 minutes of movement, mostly under 2 m/s) |
| `dataset3_rtk.txt` | 3305 | one comment line, then x y z, 5 Hz; about 9.5 minutes in the air, 5 to 10 m/s |
| `dataset4_rtk.txt` | 2475 | sample number, x y z, 5 Hz; 25 samples are missing; about 7 minutes in the air, 6 to 11 m/s |

Only the positions are used: `dronetrack/forecast.py` (`load_rtk`, `real_cases`) cleans them (GPS jumps, time on the
ground) and turns them into training cases for the path forecaster, next to the simulated flights;
`scripts/train_forecast.py` does the training. Without this folder the forecaster trains on simulated flights only.

Dataset 2 of the same collection is not here on purpose: `examples/eth_clip` and `examples/eth_long` are cut from
it, and it is the flight the forecaster is checked on. It must not be added to this folder.
