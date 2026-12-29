"""Count potentially stationary native X requests. No planner or GPU."""
from pathlib import Path
import numpy as np, sys, json
from scipy.spatial.transform import Rotation as R

def counts(w):
    result=[]
    for t in range(5):
        delta=[]
        for p in sorted((w/'native186/scores'/str(t)/'5').glob('*/tape.npz')):
            with np.load(p)as z:
                actual=z['states'][:-1,26:].reshape(-1,7).astype(np.float64)
                req=z['commands'].reshape(-1,8).astype(np.float64)
            def rot(a):return R.from_quat(np.roll(a[:,3:7],-1,axis=1))
            actual_rot=rot(actual)
            target_rot=rot(req)
            ee=actual[:,:3]-.12*actual_rot.as_matrix()[:,:,0]
            dist=np.linalg.norm(ee-req[:,:3],axis=1)*1000.0
            angle=np.rad2deg((actual_rot.inv()*target_rot).magnitude())
            delta.append(np.c_[dist,angle])
        assert len(delta)==48
        d,a=np.vstack(delta).T
        result.append(dict(task=t,requests=len(d),exact_position=int((d==0).sum()),
            within_1um=int((d<=.001).sum()),within_100um_and_01deg=int(((d<=.1)&(a<=.1)).sum()),
            within_mm_and_deg=int(((d<=1)&(a<=1)).sum()),min_mm=float(d.min()),
            median_mm=float(np.median(d)),median_deg=float(np.median(a))))
    return result

if __name__=='__main__':print(json.dumps(counts(Path(sys.argv[1]))))
