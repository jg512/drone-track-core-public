"""Low-end profile on the ETH clip: 320 px, 15 fps, at most 15 candidates per frame."""
import sys
from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
import eth_clip_eval as E
from dronetrack import camdet
E.PIPE_KW={'process_width':320.0}; E.HZ=15.0
_i=camdet.CameraDetector.__init__
def init(self,*a,**k):
    _i(self,*a,**k); self.gen.max_n=15
camdet.CameraDetector.__init__=init
for ids in ([2],[0,1,2,3],[3],[0]):
    print('lowend 320px 15Hz max_n15',ids,E.run(ids),flush=True)
