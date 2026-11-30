"""Crops for the aircraft-type classifier from the organisers' COCO splits: square around each box, side 1.6 x the
longer edge, grey, 32x32. Boxes with a longer edge under 12 px are skipped (type not resolvable)."""
import json, numpy as np, cv2
from pathlib import Path
import sys; D=Path(sys.argv[1] if len(sys.argv)>1 else 'challenge-1-cuas-tracking') / 'dataset'
def crops(split, min_px=12):
    d=json.load(open(D/split/'_annotations.coco.json')); ims={i['id']:i for i in d['images']}
    X,y,vid,ext=[],[],[],[]
    cache={}
    for a in d['annotations']:
        x0,y0,w,h=a['bbox']; m=max(w,h)
        if m<min_px: continue
        im=ims[a['image_id']]
        if im['id'] not in cache: cache={im['id']:cv2.imread(str(D/split/im['file_name']),cv2.IMREAD_GRAYSCALE)}
        g=cache[im['id']]; S=1.6*m; cx,cy=x0+w/2,y0+h/2
        c=cv2.getRectSubPix(g,(int(round(S)),int(round(S))),(float(cx),float(cy)))
        X.append(cv2.resize(c,(32,32),interpolation=cv2.INTER_AREA)); y.append(a['category_id']); vid.append(im['video_id']); ext.append(m)
    return np.array(X,np.uint8),np.array(y),np.array(vid),np.array(ext)
if __name__=='__main__':
    for sp in ('train','valid'):
        X,y,v,e=crops(sp); np.savez_compressed(f'./{sp}.npz',X=X,y=y,v=v,e=e)
        print(sp, X.shape, 'per class', np.bincount(y,minlength=3), 'clips', {int(k):np.bincount(y[v==k],minlength=3).tolist() for k in np.unique(v)})
    # how many boxes were skipped as too small
    for sp in ('train','valid'):
        X,y,v,e=crops(sp,0); print(sp,'all boxes',len(y),'>=12px',int((e>=12).sum()))
