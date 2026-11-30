"""ETH clip with emulated mast sway (still for 2 s, then up to +-40 px x / +-20 px y at 0.25-0.31 Hz, phase per camera).
    python scripts/eval/eth_sway_emulation.py default   (or: off = auto_moving disabled)
single-camera eval with auto_moving default vs off."""
import sys, numpy as np, cv2
from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
import eth_clip_eval as E
from dronetrack import camdet
mode = sys.argv[1]
class SwayCap:
    def __init__(self, path):
        self.c = cv2.VideoCapture(path); self.k = 0; self.cam = int(path.split('cam')[-1][0])
        import csv; self.ts=[float(r['t_s']) for r in csv.DictReader(open(path.replace('.mp4','_frames.csv')))]
    def read(self):
        ok, im = self.c.read()
        if not ok: return ok, im
        t = self.ts[min(self.k, len(self.ts)-1)]; self.k += 1
        ph = self.cam * 1.3
        ramp = float(np.clip((t - 2.0) / 1.0, 0, 1))   # still for the first 2 s (commissioning), then sway
        dx, dy = ramp*40*np.sin(2*np.pi*0.25*t+ph), ramp*20*np.sin(2*np.pi*0.31*t+ph*0.7)
        M = np.float32([[1,0,dx],[0,1,dy]])
        return True, cv2.warpAffine(im, M, (im.shape[1], im.shape[0]), borderMode=cv2.BORDER_REPLICATE)
E.cv2 = type('m', (), {'VideoCapture': SwayCap})
if mode == 'off':
    _i = camdet.CameraDetector.__init__
    def init(self, *a, **k): k['auto_moving'] = False; _i(self, *a, **k)
    camdet.CameraDetector.__init__ = init
for ids in ([0,1,2,3],[2],[0]):
    print(mode, ids, E.run(ids), flush=True)
