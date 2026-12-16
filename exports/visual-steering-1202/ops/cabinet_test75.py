from cabinet_preview75 import api,predict
from cabinet_release75 import action_plan
import numpy as np,sys,json,os
from pathlib import Path
sim=api()
H=Path(sys.argv[1]);seed=int(sys.argv[2])
p=sim['EVALUATION']/f'cabinet-fixed73-recenter-44500-cabinet-train-origin192-v1/formal/A/seed-{seed}'
a=action_plan(p)
out={}
for t in ([200] if seed==1842 else [200,250]):
    with np.load(p/f'input-{t:04}.npz')as f:plan=np.vstack((a[:t],f['actions']))
    out[t]=predict(sim,seed,plan,'carry')
    (H/f'test75-{seed}.json').write_text(json.dumps(out))
os._exit(0)
