"""GAR recovery CPU replay. Use the same recovery JSONL and runtime as pool140c.py."""
import sys, json, os, io, contextlib, gc
import numpy as np
from pool140 import api, simple, tape
from pool140c import controller as previous
from chain110 import Carry
from fixed_policy import observe
from drawer_tools import functions


def approach(c, x, parts, mode):
    s,h,e = ([s for name,s,e,col in parts if name=='approach_pick'][0],
             [e for name,s,e,col in parts if name=='approach_pick'][0],
             [e for name,s,e,col in parts if name=='pick'][0])
    ref=c[s-1:e,:6]
    d=np.linalg.norm(np.diff(ref,axis=0),axis=1)
    status=dict(start=s,above=h,pick=e,points=[h,e],speed=np.degrees(d).round(2).tolist())
    if mode=='adaptive':
        # Candidate extraction uses demonstration actions only. The executor sees 1 or 2 poses.
        from render137 import fk
        dest=s+1+int(np.flatnonzero(d>1e-4)[-1])
        start,target=fk(LEFT,c[[s-1,dest-1],:6])
        lateral=np.linalg.norm(target[:2]-start[:2])
        drop=start[2]-target[2]
        path=float(d.sum())
        mode='one' if lateral<drop and path<np.pi/2 else 'semantic'
        status.update(variant=mode,lateral_mm=round(float(1000*lateral),2),
                      drop_mm=round(float(1000*drop),2),joint_travel_deg=round(float(np.degrees(path)),2))
    if mode in ('pause','settle','quintic','one','measured','hold','ramp','linear'):
        # A pause marks the end of approach and the start of the final descent.
        floor,ceiling=round(.35*len(d)),round(.8*len(d))
        top=s+floor+int(np.argmin(d[floor:ceiling]))+1
        # The hand may be stationary before the closing command begins.
        dest=e if mode=='pause' else s+1+int(np.flatnonzero(d>1e-4)[-1])
        status.update(points=[top,dest] if mode!='one' else [dest])
        pairs=((s,top),(top,dest)) if mode!='one' else ((s,dest),)
        for l,r in pairs:
            if mode=='measured':
                l+=1
                x[l-1,:6]=c[l-1,:6]
                status['points'].append(l)
            if mode in ('hold','ramp'):
                shift=1 if mode=='hold' else 2
                x[l:l+shift,:6]=x[l-1,:6]
                l+=shift
            w=np.linspace(0.,1.,r-l+1)[1:,None]
            if mode=='linear':pass
            elif mode=='quintic':w=w*w*w*(10+w*(6*w-15))
            else:w=w*w*(3-2*w)
            x[l:r,:6]=x[l-1,:6]+w*(c[r-1,:6]-x[l-1,:6])
        x[dest:e,:6]=x[dest-1,:6]
    elif mode!='semantic':raise ValueError(mode)
    status.update(max_deg=round(float(np.degrees(np.abs(x[s:e,:6]-c[s:e,:6])).max()),3))
    return status


def trial(sim, row, mode):
    k, i, m, a, b, cmds, state = row
    if k!='retry75':return previous(sim,row,'gated')
    c, q = np.asarray(cmds), np.asarray(state)
    x = tape(k,m,a,b,c)
    sparse, parts = simple(k,m,a,b,c,q,True)
    x[a:b]=sparse[a:b]
    status = dict(k=k,i=i,seed=m['seed'],boundary=b,interpolation=mode,**approach(c,x,parts,mode))
    ep=sim['restore'](m['seed'])
    task=ep.task
    origin=sim['points'](task).copy()
    probe=sim['touched'](task,[task.object,task.cabinet])
    def current():
        return observe(task,ep.env._robot_state(ep.sub),sim['points'](task),probe())
    for j,u in enumerate(x[:b],1):
        task.take_action(u.copy(),action_type='qpos')
        if j==status['pick']:
            obs=current()
            status['at_pick_mm']=np.round(1000*(obs['xyz'][0]-obs['left'][:3]),1).tolist()
    obs=current()
    offset=obs['xyz'][0]-obs['left'][:3]
    status.update(entry=int(probe()[0,0]),tcp_mm=(1000*offset).round(2).tolist(),
                  up_mm=round(1000*float(obs['xyz'][0,2]-origin[0,2]),2))
    if offset[2]>=-.020:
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
    if sys.argv[1]=='adaptive' and "LEFT" not in globals():
        from pathlib import Path
        LEFT=json.loads(Path(__file__).with_name("left137.json").read_text())
    sim=api()
    for row in map(json.loads,sys.stdin):
        with contextlib.redirect_stdout(io.StringIO()):
            result=trial(sim,row,sys.argv[1])
        print('P140 '+json.dumps(result),flush=True)
        gc.collect()
    os._exit(0)
