"""CPU replay of one stage-based reduction rule. Input and runtime follow pool140.py."""
import os, sys, json, contextlib, io, gc
import numpy as np
from pool140 import api, simple, simplify, tape, play
from chain110 import Carry
from fixed_policy import observe
from drawer_tools import functions


def controller(sim, row, mode):
    k, i, m, a, b, cmds, state = row
    c, q = np.asarray(cmds), np.asarray(state)
    x = tape(k,m,a,b,c)
    sparse, parts = simple(k,m,a,b,c,q,True)
    fine, marks = simplify(k,m,a,b,c,q,2.)
    status = dict(k=k,i=i,seed=m['seed'],boundary=b)
    if k=='placement75':
        x[a:b]=fine[a:b]
        status.update(interpolation='fine')
    elif k=='prevent113':
        x[a:b]=fine[a:b]
        status.update(interpolation='fine')
        for name,s,e,col in parts:
            if name=='withdraw' and (mode=='all' or not any(stage=='left_open' for stage,*_ in parts)):
                x[s:e]=sparse[s:e]
                status.update(interpolation='fine+withdraw')
    else:
        x[a:b]=sparse[a:b]
        status.update(interpolation='semantic')
    if k!='retry75':
        return dict(**status, **play(sim,m['seed'],x,a,b,q))

    for name,s,e,col in parts:
        if name in ('approach_pick','pick'):
            x[s:e]=c[s:e]
    ep=sim['restore'](m['seed'])
    task=ep.task
    origin=sim['points'](task).copy()
    probe=sim['touched'](task,[task.object,task.cabinet])
    def current():
        return observe(task,ep.env._robot_state(ep.sub),sim['points'](task),probe())
    for u in x[:b]:
        task.take_action(u.copy(),action_type='qpos')
    obs=current()
    offset=obs['xyz'][0]-obs['left'][:3]
    status.update(interpolation='semantic+pick',entry=int(probe()[0,0]),
                  tcp_mm=(1000*offset).round(2).tolist(),
                  up_mm=round(1000*float(obs['xyz'][0,2]-origin[0,2]),2))
    if mode=='gated' and offset[2]>=-.020:
        for j,u in enumerate(x[b:],1):
            task.take_action(u.copy(),action_type='qpos')
            if task.eval_success:break
        o,z=sim['points'](task)
        return dict(**status,route='original',success=bool(task.eval_success),end=j+b,xy_mm=np.round((o-z)*1000,1).tolist())
    status['route']='Carry'
    try:
        ctl=Carry(obs,origin,*functions(task.robot))
    except ValueError as exc:
        return dict(**status,success=False,reason=str(exc))
    for j in range(1,101):
        task.take_action(ctl.step(obs).copy(),action_type='qpos')
        obs=current()
        if task.eval_success:break
    o,z=obs['xyz']
    return dict(**status,success=bool(task.eval_success),end=j+b,xy_mm=np.round((o-z)*1000,1).tolist())


if __name__=='__main__':
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert sys.argv[1] in ('all','gated')
    sim=api()
    for row in map(json.loads,sys.stdin):
        with contextlib.redirect_stdout(io.StringIO()):
            result=controller(sim,row,sys.argv[1])
        print('P140 '+json.dumps(result),flush=True)
        gc.collect()
    os._exit(0)
