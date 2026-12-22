"""Test small shifts of the first release at the exact rejected placement."""
from pathlib import Path
import os,sys,json
H=Path(__file__).resolve().parent
if sys.argv[1]=='check':
    import runmaterial147 as host
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(4)as ex:
        print(list(ex.map(lambda n:host.call('release152.py',str(n)),range(4))),flush=True)
    sys.exit()
import numpy as np
from cabinet_preview75 import api
sim=api()
with np.load(H/'more152/929.npz')as z:
    prefix=z['past'];moves=z['tape']
for delay in [0,1,2,3,4,5,-1,-2][int(sys.argv[2])::4]:
    ep=sim['restore'](929)
    task=ep.task
    cmd=moves.copy()
    i=int(np.flatnonzero(moves[:,6]>.9)[0])
    if delay>=0:
        cmd=np.concatenate([moves[:i],np.repeat(moves[i-1:i],delay,axis=0),moves[i:]])
    else:
        cmd[i+delay:i,6]=1.
    cmd=np.vstack((cmd,[cmd[-1]]*12))
    for c in np.vstack([prefix,cmd]):
        task.take_action(c.copy(),action_type='qpos')
        if task.eval_success:break
    win=bool(task.eval_success);steps=int(task.take_action_cnt)
    for _ in range(200):task.scene.step()
    stable=bool(task.check_success())
    r=dict(delay=delay,ok=win,steps=steps,stable=stable,open=i)
    if win and stable:np.savez(H/f'open152-{delay}.npz',past=prefix,tape=cmd[:steps-len(prefix)])
    (H/f'open152-{delay}.json').write_text(json.dumps(r))
os._exit(0)
