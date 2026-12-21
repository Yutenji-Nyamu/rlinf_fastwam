"""Export seven thin traces from the matrix, no frames or personal paths."""
from pathlib import Path
import sys,json
import numpy as np

base=Path(sys.argv[1])/'guided-selection'
out={}
for spec in json.loads((base/'candidates.json').read_bytes()):
    model,k=spec['step'],spec['budget']
    if (model,k) not in [(44000,0),(50000,1)]: continue
    directory=base/'rollouts'/spec['label']/'formal/A'
    for seed in ([1258,61,1471,1692,1805,1519] if model==44000 else [61]):
        path=directory/f'seed-{seed}'
        with np.load(path/'scorer.npz',allow_pickle=False) as log:
            a=log['step_xyz_tcp_grip_qpos']
        init=json.loads((path/'initial.json').read_bytes())
        vals=np.column_stack((a[:,0],(a[:,1:3]-a[:,4:6])*1000,(a[:,3]-init['xyz'][0][2])*1000,a[:,13]*100))
        assert len(vals) in (289,700)
        out[str(seed) if model==44000 else 'fp']=np.round(vals[199:].astype(float),1).tolist()
print(json.dumps(out))
