"""Compare first policy observations and fixed-noise predictions across the current pair."""
import json
import sys
import numpy as np

def compare(reference, candidate):
    arm=[0,1,2,3,4,5,7,8,9,10,11,12]
    with np.load(reference) as a, np.load(candidate) as b:
        def rgb(x,y):
            return np.abs(x.astype(np.int16)-y.astype(np.int16)).reshape(len(x),-1).mean(1).tolist()
        delta=b["actions"]-a["actions"]
        return dict(rgb=[rgb(a["main"],b["main"]), *[rgb(a["wrist"][:,i],b["wrist"][:,i]) for i in (0,1)]],
                    state_max=float(np.max(np.abs(a["state"]-b["state"]))),
                    arm_deg=np.rad2deg(np.sqrt((delta[:,:,arm]**2).mean((1,2)))).tolist(),
                    jaw=np.abs(delta[:,:,[6,13]]).mean((1,2)).tolist())
if __name__=="__main__":
    print(json.dumps(compare(*sys.argv[1:])))
