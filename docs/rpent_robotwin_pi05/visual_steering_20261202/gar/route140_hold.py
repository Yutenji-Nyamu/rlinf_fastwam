"""Replay a pending 50-command candidate and finish opening in a CPU-only fork."""
import json
import gc
import io
import os
from pathlib import Path
import sys
import contextlib

import numpy as np


def split(a):
    origin=a[0,:6].reshape(2,3)
    w=np.zeros((len(a)+147,16))
    w[99,1:]=a[1]
    w[149:,1:]=a[2:]
    w[:,0]=np.arange(1,len(w)+1)
    return w,w[:,-1],origin,bool(a[0,-1])


def first_open(jaw):
    i=np.flatnonzero(jaw[200:]>.05)
    return 199+int(i[0]) if len(i) else None


def partial(w,jaw,t):
 if t is None or t>=249 or len(w)<250:return False
 e=w[:,1:4]-w[:,4:7]; d=abs(e[:,:2]).max(1)
 moving=np.linalg.norm(e[249]-e[248])>.01
 far=np.linalg.norm(w[249,1:4]-w[249,7:10])>.08
 return d[t]<=.05 and .20<jaw[249]<.8 and ((far and moving) or d[249]>.05)


def extend(sim,folder,seed):
    ep=sim['restore'](seed)
    task=ep.task
    previous=np.load(folder/'scorer.npz')['step_xyz_tcp_grip_qpos']
    commands=np.concatenate([np.load(folder/f'input-{i:04}.npz')['actions'][:50] for i in range(0,250,50)])
    exact=0.
    for i,a in enumerate(commands):
        task.take_action(np.asarray(a,dtype=float).copy(),action_type='qpos')
        exact=max(exact,float(abs(sim['points'](task).ravel()-previous[i,1:7]).max()))
    assert exact<1e-5 and not task.eval_success
    # No later model action, image or success label goes into this projection.
    history=[]
    for i in range(200):
        task.robot.set_gripper(1.,'left')
        task.scene.step()
        if i+1 in (10,25,50,100,200):
            obj,drawer=sim['points'](task)
            delta=obj-drawer
            history.append([i+1,round(1000*float(np.max(abs(delta[:2]))),3),
                            round(1000*float(delta[2]),3),bool(task.check_success())])
    return dict(error=exact,hold=history)


if __name__=='__main__':
    from cabinet_preview75 import api
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    root=Path(sys.argv[1])/'guided-selection'
    sims=api()
    specs={f"{c['step']}_{c['budget']}":c['label'] for c in json.loads((root/'candidates.json').read_bytes())}
    for key in json.loads(sys.argv[4])[int(sys.argv[2])::int(sys.argv[3])]:
        spec,num=key.rsplit('_',1)
        with contextlib.redirect_stdout(io.StringIO()):
            result=extend(sims,root/'rollouts'/specs[spec]/'formal/A'/f'seed-{num}',int(num))
        print('C140 '+json.dumps([key,result]),flush=True)
        gc.collect()
    os._exit(0)
