"""Optional deep checker: a small single-frame object detector, run now and then, that answers one question:
"is there a flying object here?". It covers the one case motion cannot: a target that does not move in the
image (a hovering drone, or a drone the turret camera is following).

No model is shipped. Any ONNX detector with the common YOLOv8-style output (1, 4 + classes, N; boxes as
centre x, y, width, height at the network input size) works. All classes are treated as "object": deciding
drone vs bird stays with the track classifier. Note the licence of whatever model you plug in (Ultralytics
YOLO weights are AGPL-3.0, which is not compatible with shipping them inside this Apache-2.0 package).

Measured with a YOLOv8n (416 px) trained on Halmstad, Anti-UAV dev, NPS dev and CDnet-with-pasted-drones,
on held-out clips (per-frame recall, ours / checker / both):
  Anti-UAV IR, camera follows the drone   0.56 / 0.61 / 0.84
  ETH (never used in any training)        0.98 / 0.46 / 0.99
Turret on 30 held-out Anti-UAV clips: target kept in 27/30 with the checker every 5th frame, 21/30 without
(promising, not settled: the rule was chosen after one earlier held-out run, see docs/results.md).
Use it for the turret only: class-agnostic, it fires on birds and aircraft about once per frame, so it must not
start or feed tracks in the fixed-camera pipeline.
Cost: about 6x our whole per-frame detector per call at 416 px, so it is run rarely, not on every frame.
"""
from __future__ import annotations
import numpy as np
import cv2


class DeepChecker:
    def __init__(self, onnx_path: str, imgsz: int = 416, conf: float = 0.25, threads: int = 1):
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = threads; so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(onnx_path, so, providers=['CPUExecutionProvider'])
        self.inp = self.sess.get_inputs()[0].name; self.S, self.conf = imgsz, conf

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        """frame: BGR or grey image. Returns (N, 5): centre x, centre y, width, height (pixels of frame), score."""
        im = frame if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        H, W = im.shape[:2]; r = self.S / max(H, W); nh, nw = int(round(H * r)), int(round(W * r))
        pad = np.full((self.S, self.S, 3), 114, np.uint8); pad[:nh, :nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
        o = self.sess.run(None, {self.inp: pad[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255})[0][0].T
        p = o[:, 4:].max(1); m = p >= self.conf
        b = o[m, :4] / r; p = p[m]
        if not len(b):
            return np.zeros((0, 5))
        keep = cv2.dnn.NMSBoxes([[float(x - w / 2), float(y - h / 2), float(w), float(h)] for x, y, w, h in b], p.tolist(), self.conf, 0.5)
        k = np.array(keep).reshape(-1)
        return np.c_[b[k], p[k]]
