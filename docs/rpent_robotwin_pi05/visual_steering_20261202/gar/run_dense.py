"""Commands in 17_dense.md. Each evaluation is independent of the production queue."""
import sys,json
from pathlib import Path
z=Path(sys.argv[1])
mode=sys.argv[2]
if mode=='extract':
    from demo_playback import demos
    print(json.dumps([[seed,a.tolist()]for seed,a in demos(z)]))
    sys.exit()

import numpy as np
p=Path(sys.argv[1]).parents[1]
path=p/'ops/cabinet_cpu_replay.py'
api=dict(__name__='__main__',__file__=str(path))
exec(compile(path.read_text().split('if __name__=="__main__":')[0],str(path),'exec'),api)
api['enable']()
ev=api['EVALUATION']

from demo_playback import replay,compress,preserve_events
from right_open import trial,paired
actions=dict(json.loads(Path(sys.argv[3]).read_bytes()))
if mode in ('open','paired'):
    bank=json.loads((p/'public/cabinet-train-origin192-v1.json').read_bytes())
    ref_x=bank['by_seed']['0']['initial_xyz'][1][0]
    folder=ev/'cabinet-placement75-early-36000-cabinet-train-origin192-v1/formal/A'
    cal=json.loads(Path(__file__).with_name('vision107.json').read_bytes())['calibration']
    part,parts=map(int,sys.argv[4:6])
    seeds=(list(actions) if mode=='paired' else list(map(int,bank['seeds'])))[part::parts]
    for seed in seeds:
        if mode=='paired':
            print(json.dumps(paired(api,seed,actions[seed],actions[0],ref_x,folder/f'seed-{seed}',cal)))
        else:
            print(json.dumps(trial(api,seed,actions[0],ref_x,folder/f'seed-{seed}',cal)))
elif mode=='teacher':
    n=sys.argv[4]
    for seed,a in actions.items():
        q=np.asarray(a)
        if n=='event':
            moved,kept=preserve_events(q)
            print(json.dumps(dict(kept=kept,**replay(api,seed,moved))))
        else:
            print(json.dumps(replay(api,seed,q if int(n)==50 else compress(q,int(n)))))
else:raise ValueError(mode)
