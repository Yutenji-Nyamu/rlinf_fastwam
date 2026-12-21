"""Six targeted CPU replay contrasts from the failed or low-density trajectories.
Use pool140_extract.py JSONL and the same CPU environment as pool140.py.
"""
import json, os, sys, contextlib, io, gc
import numpy as np
from pool140 import api, tape, simple, play
from chain110 import Carry
from drawer_tools import functions,give_targets
from fixed_policy import observe


def inspect70(sim,m,a,b,x):
    ep=sim['restore'](m['seed'])
    t=ep.task
    probe=sim['touched'](t,[t.object,t.cabinet])
    start=sim['points'](t)
    stages={s['stop']:s for s in m.get('stages',[])}
    samples=[]
    first_loss=None
    last_hold=None
    for j,u in enumerate(x,1):
        t.take_action(u.copy(),action_type='qpos')
        if j>=a:
            xyz=sim['points'](t)
            st=ep.env._robot_state(ep.sub)
            dt=xyz[0]-xyz[1]
            held=int(probe()[0,0])
            if held==3:last_hold=j
            elif j>b and first_loss is None:first_loss=j
            if j in stages or j==b or j>b and (j%4==0 or held!=3):
                info=stages.get(j,{})
                samples.append(dict(t=j,stage=info.get('stage'),expected=info.get('bits'),
                h=held,object_mm=(1000*dt).round(1).tolist(),
                teacher_mm=(1000*np.diff(np.array(info['xyz'])[::-1],axis=0)[0]).round(1).tolist() if 'xyz' in info else None,
                target=float(u[6]),tcp=(1000*(np.asarray(st['left_tcp_pose'][:3])-xyz[1])).round(1).tolist()))
        if t.eval_success:break
    return dict(success=bool(t.eval_success),last_hold=last_hold,first_loss=first_loss,samples=samples)


def retime(x,m,scale):
    start=next(s['stop'] for s in m['stages'] if s['stage']=='lift')
    end=next(s['stop'] for s in m['stages'] if s['stage']=='above')
    times=np.linspace(start-1,end-1,round(scale*(end-start))+1)[1:]
    y=np.stack([np.interp(times,np.arange(len(x)),v) for v in x.T],1)
    return np.vstack([x[:start],y,x[end:]])

def recovery(sim,m,x,cut,kind):
    ep=sim['restore'](m['seed'])
    t=ep.task
    origin=sim['points'](t).copy()
    probe=sim['touched'](t,[t.object,t.cabinet])
    def current():return observe(t,ep.env._robot_state(ep.sub),sim['points'](t),probe())
    for u in x[:cut]:t.take_action(u.copy(),action_type='qpos')
    obs=current()
    entry=int(probe()[0,0])
    goal=give_targets(obs,origin)[0]
    try:
        ctrl=kind(obs,origin,*functions(t.robot))
        for j in range(100):
            t.take_action(ctrl.step(obs).copy(),action_type='qpos')
            obs=current()
            if t.eval_success:break
    except ValueError as exc:
        return dict(success=False,error=str(exc))
    o,z=obs['xyz']
    return dict(success=bool(t.eval_success),goal=goal,entry=entry,open=ctrl.open,added=j+1,
        contact=int(probe()[0,0]),mm=np.round((o-z)*1000,1).tolist())


def refine(k,m,a,b,c,q,limit,budget=999):
    segment,parts=simple(k,m,a,b,c,q,True)
    extra=[]
    for col,width in ((0,6),(7,6),(6,1),(13,1)):
        sl=slice(col,col+width)
        v=np.vstack([q,c[a:b]])[:,sl]
        x=np.vstack([q,segment[a:b]])[:,sl]
        baseline=x.copy()
        cutoff=np.deg2rad(limit) if width==6 else .05
        weights={0}
        for role,l,r,j in parts:
            if col==j:
                weights.add(l-a)
                weights.add(r-a)
        # Fit only the residual at places where the proposed stage movement departs from execution.
        while True:
            err=np.max(abs(x-v),axis=1)
            j=int(np.argmax(err))
            if err[j]<=cutoff or len(extra)>=budget:break
            phase=next((p for p,s,e,axis in parts if axis==col and s<=a+j<=e),'hold')
            extra.append((phase,int(a+j),col))
            weights.add(j)
            w=sorted(weights)
            r=v-baseline
            x=baseline+np.stack([np.interp(np.arange(len(x)),w,colr[w])for colr in r.T],1)
        segment[a:b,sl]=x[1:]
    return segment,parts,extra


def simulate(sim,kind,row,mode):
    k,i,m,a,b,c,q=row
    c=np.asarray(c);q=np.asarray(q)
    x=tape(k,m,a,b,c)
    d,parts=simple(k,m,a,b,c,q,True)
    team=(k,i)
    if kind=='trace':
        if team not in (('placement75',0),('prevent113',4),('retry75',8)):return
        if k=='placement75':x[a:b]=d[a:b]
        return inspect70(sim,m,a,b,x)
    if kind in ('refined','few'):
        if k not in ('placement75','prevent113'):return
        budget,limit=999,2.
        if kind=='few':
            if team not in (('placement75',0),('placement75',6),('placement75',7),
                            ('prevent113',1),('prevent113',7)):return
            budget=mode+1
            if m['trigger'][1]=='carry':
                limit=1./budget
                budget=99
        d,parts,extra=refine(k,m,a,b,c,q,limit,budget)
        if not extra:return
        x[a:b]=d[a:b]
        result=play(sim,m['seed'],x,a,b,q)
        result.update(extra=extra)
        if kind=='few':result['limit']=limit
        return result
    if team not in (('retry75',8),('prevent113',4)):return
    if kind=='slower':
        scale=[1.25,1.5,2.][mode]
        y=retime(x,m,scale)
        return dict(scale=scale,extra=len(y)-len(x),**play(sim,m['seed'],y,a,b,q))
    if kind=='isolated':
        if k!='retry75':return
        ref=x.copy()
        x[a:b]=d[a:b]
        segment=[(100,114),(114,146),(146,166),(166,265),(265,279),(100,166)][mode]
        x[slice(*segment)]=ref[slice(*segment)]
        return dict(mode=mode,segment=segment,**recovery(sim,m,x,b,Carry))
    if kind=='handoff':
        if k=='retry75':
            if mode==2:x[a:b]=d[a:b]
            cut=b if mode!=1 else m['lift_end']
            return dict(mode=mode,**recovery(sim,m,x,cut,Carry))
        stage=next(s for s in m['stages'] if s['stage']=='withdraw')
        start=stage['start'];stop=stage['stop']
        if mode==0:x[start:stop]=d[start:stop]
        if mode==1:
            e=next(s for s in m['stages'] if s['stage']=='home')['stop']
            x[a:e]=d[a:e]
        if mode==2:x[stop:b]=d[stop:b]
        return dict(mode=mode,**play(sim,m['seed'],x,a,b,q))
    raise ValueError(kind)


if __name__=='__main__':
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    sim=api()
    kind=sys.argv[1]
    for row in map(json.loads,sys.stdin):
        for mode in range(dict(trace=1,refined=1,few=2,slower=3,handoff=3,isolated=6)[kind]):
            with contextlib.redirect_stdout(io.StringIO()):
                result=simulate(sim,kind,row,mode)
            if result is not None:
                print('P140 '+json.dumps(dict(k=row[0],i=row[1],seed=row[2]['seed'],**result)),flush=True)
            gc.collect()
    os._exit(0)
