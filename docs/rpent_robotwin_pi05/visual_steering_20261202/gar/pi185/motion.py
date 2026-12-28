"""Check image motion and occlusion for the 20 real intervals. CPU only, no training."""
import os, json
from pathlib import Path
import cv2
import numpy as np
from teacher import data,D

def flow(a,b):
    gray=lambda x:cv2.cvtColor(x,cv2.COLOR_RGB2GRAY)
    return cv2.calcOpticalFlowFarneback(gray(a),gray(b),None,.5,4,21,4,7,1.5,0)

def measure(a,b):
    # For each pixel at the later time, sample the corresponding earlier pixel.
    back=flow(b,a)
    xy=np.indices(a.shape[:2],dtype=np.float32)[::-1].transpose(1,2,0)+back
    def remap(x):return cv2.remap(x,xy,None,cv2.INTER_LINEAR)
    h,w=a.shape[:2]
    support=((xy>=0)&(xy<np.array([w-1,h-1]))).all(-1)
    consistency=np.linalg.norm(back+remap(flow(a,b)),axis=-1)
    trusted=support & (consistency<1.5)
    def mae(im):return np.abs(im.astype('f')-b).mean(-1)
    raw,warp=mae(a),mae(remap(a))
    return [raw.mean(),raw[trusted].mean(),warp[trusted].mean(),trusted.mean(),
            np.linalg.norm(back[trusted],axis=-1).mean()]

if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    cv2.setNumThreads(2)
    intervals=[]
    for task,seed,rgb,_,_ in data():
        for pair in range(4):
            intervals.append([measure(a,b) for a,b in zip(rgb[pair],rgb[pair+1])])
    out=np.array(intervals)
    assert np.isfinite(out).all() and out.shape==(20,3,5)
    stats=dict(frames=25,paired_views=60,columns=['all_mae','valid_mae','valid_aligned_mae',
        'valid_fraction','valid_motion_px'],means=dict(zip(['head','left','right'],out.mean(0).tolist())))
    print(stats)
    (D/'motion.json').write_text(json.dumps(stats,indent=2))
