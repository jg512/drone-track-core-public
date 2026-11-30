# Experimental: candidate CNN fine-tuned on the EDTH 2026 Challenge 1 clips (variant A)

`cnn_c1_A.onnx` - same architecture as the shipped `cnn_detector.onnx`, fine-tuned from it on detector crops from the
organisers' four labelled tracking clips (seq 1-4) plus a replay of the bundled ETH clip's crops (labelled 1 at the
ETH truth position, else the shipped CNN's own score). Recipe: `scripts/train_c1/train_cnn_loco.py`. Not the default.
The organisers' data terms for anything beyond the hackathon were not checked, so the weights are not in this
repository. The recipe and the numbers are kept. With your own copy of the file:

    dt.Pipeline.single_camera(W, H, cnn_path='path/to/cnn_c1_A.onnx')

Held out (each clip scored by a model trained without it; `scripts/train_c1/eval_loco.py`), organiser scorer
MOTA / IDF1 / track continuity on seq 1-4, boxes from `dronetrack.boxes.object_box`:

| | MOTA | IDF1 | continuity | point recall seq 1 / 2 / 3 / 4 |
|---|---|---|---|---|
| shipped CNN | -0.103 | 0.114 | 0.062 | 0 / 0 / 0 / 40 % |
| this CNN (variant A) | -0.036 | 0.316 | 0.221 | 68 / 31 / 0 / 83 % |
| organisers' starter kit (trained on their train split, never saw these clips) | -0.013 | 0.248 | 0.432 | - |

Why it is not the default:
* On the organiser score it is now better than the shipped CNN on all three numbers, and above the starter kit on
  IDF1 (still below it on MOTA and continuity). Boxes are from `object_box`, whose growing window was developed on
  seq 1 (so seq 1's box numbers are not held out): correct boxes (IoU >= 0.5) seq 1 40 of 102, seq 2 7 of 22,
  seq 4 78 of 145. With the earlier fixed window, MOTA was -0.171.
* On the ETH clip the alarm levels change: 4 cameras WATCH at 4.1 s (shipped 9.1) but DRONE at 14.2 s (12.2);
  camera 2 alone DRONE at 14.1 s (6.5) with 2 IDs. The track classifier was fitted to the shipped CNN's scores and
  its training data (Halmstad, CDnet) is not available to refit it. A score map back onto the shipped scale was
  tried once and made it worse (4 cameras: no DRONE).
* ETH is in-sample for this CNN (replay), so ETH is only a regression check here.
Tried and dropped: pasting organiser train-split objects (variant B, the declared primary: more false tracks,
MOTA -0.414) and doubled hard negatives (C, -0.345). seq 3 (drone of 2-3 px in dust) stays at 0 in every variant.
