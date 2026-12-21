"""Conservative filter for missing finger contacts. All possible hits get a CPU replay."""
import numpy as np
import os,sys,json
from pathlib import Path
from route141 import screen


def potential(f):
    origin=json.loads((f/'initial.json').read_bytes())['xyz']
    with np.load(f/'scorer.npz',allow_pickle=False) as data:
        w=data['step_xyz_tcp_grip_qpos'][:300,1:15]
    # The reset TCP and handle are not queried by screen(). Only the initial
    # object/goal and the open grippers are used before the first command.
    state=np.zeros((len(w)+1,19))
    state[0,:6]=np.asarray(origin).ravel()
    state[0,12:14]=1.
    state[1:,:14]=w
    for t in range(0,len(w),50):
        block=state[t+1:t+51]
        with np.load(f/f'input-{t:04}.npz',allow_pickle=False) as data:
            cmd=data['actions'][:len(block)]
        alerts=[]
        for bit in (0,3):
            # Reset contact remains zero. Contact tests are positive except
            # empty_grip. Each alarm depends on at most one polarity, and a
            # preceding alarm already qualifies a case for exact replay.
            state[1:t+51,17]=bit
            hit=screen(state[:t+1],block,cmd)
            if hit:alerts.append(hit['reason'])
        if alerts:return [t,alerts]


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    root=Path(sys.argv[1])/'guided-selection'
    for spec in json.loads((root/'candidates.json').read_bytes())[int(sys.argv[2])::int(sys.argv[3])]:
        d=root/'rollouts'/spec['label']/'formal/A'
        flags={}
        for f in sorted(d.glob('seed-*')):
            seed=f.name[5:]
            event=potential(f)
            if event:flags[seed]=event
        assert len(list(d.glob('seed-*')))==192
        key=str(spec['step'])+'_'+str(spec['budget'])
        print('C141 '+json.dumps([key,flags]),flush=True)
