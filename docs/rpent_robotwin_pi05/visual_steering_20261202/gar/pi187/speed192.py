"""Time actual RPent commands without a model. Compare native and boundary-only render on two cards."""
import pure188 as n
import subprocess,ast,sys,json,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
D=n.D.parent/'prompt192/timing'
D.mkdir(exist_ok=True,parents=True)
BODY=r"""
    import hashlib
    from collections import Counter
    tick=time.perf_counter
    task=runtime._sub_env(0).task
    durations=Counter()
    counts=Counter()
    trace=[];shots=[];blocks=[];targets=[]
    raw_step=runtime.step
    raw_take=task.take_action
    raw_obs=runtime.venv.get_obs
    raw_render=task._update_render
    cached=raw_obs()
    endstep=0
    def timed(label,fn,*a,**kw):
        t0=tick()
        try:return fn(*a,**kw)
        finally:durations[label]+=tick()-t0;counts[label]+=1
    def take(*a,**kw):
        if fast:
            task._update_render=lambda *a,**kw:None
        else:
            task._update_render=lambda *a,**kw:timed('update',raw_render,*a,**kw)
        try:return timed('take',raw_take,*a,**kw)
        finally:task._update_render=raw_render
    def get(*a,**kw):
        global cached
        if fast and len(trace)+1<endstep:
            counts['discarded']+=1
            return cached
        cached=timed('get_obs',raw_obs,*a,**kw)
        return cached
    def step(*a,**kw):
        targets.append(np.asarray(a[0] if a else kw['action']).reshape(-1).copy())
        z=timed('step',raw_step,*a,**kw)
        rs=z[-1]['robot_state']
        trace.append(np.hstack([np.asarray(rs[side+'_'+part]).reshape(-1) for side in ('left','right')for part in ('eef_pose','tcp_pose','gripper')]+[np.asarray(z[i]).reshape(-1) for i in (1,2,3)]))
        return z
    runtime.step=step
    task.take_action=take
    runtime.venv.get_obs=get
    def snap():
        r=timed('view',kit.execute_tool,'view_env_state',{})
        shots.append([hashlib.sha256(b).hexdigest()for b in r.images])
    snap()
    for record in logged:
        c=record['decision']['call']
        endstep=record['steps']
        start=len(trace)
        u=tick()
        result=kit.execute_tool(c['tool'],c['args'])
        blocks.append([c['tool'],start,len(trace),round(tick()-u,4)])
        snap()
    assert len(trace)==len(targets)>0
    np.savez(target/'arrays.npz',traj=trace,inputs=targets)
    (target/'timing.json').write_text(json.dumps(dict(timing=dict(durations),counts=dict(counts),blocks=blocks,frames=shots)))
"""
def build(cfg,gpu,fast):
    dest=D/str(gpu)/str(fast)
    dest.mkdir(exist_ok=True,parents=True)
    c=n.make(cfg,gpu,True)
    parent=c[-1]
    src=ast.literal_eval(next(k.value for k in ast.parse(parent).body if isinstance(k,ast.Assign) and getattr(k.targets[0],'id',None)=='program'))
    records=n.read(n.D/f"{cfg['t']}-{cfg['s']}"/'result.json')['history']
    moves=[]
    for r in records:
        moves.append(dict(steps=r['steps'],decision=dict(call=r['decision']['call'])))
        if r['steps']>=85:break
    core=src[:src.index('    obs(None)\n    while True:')]+BODY+src[src.index('\nfinally:\n    try:\n        if kit'):]
    core=core.replace('target=Path(root)',f'target=Path({str(dest)!r})')
    core=f'fast={fast!r}\nlogged={moves!r}\n'+core
    assert 'emit(**outcome)' not in core and str(dest) in core
    compile(core,'bench192','exec')
    c[-1]=parent.replace(repr(src),repr(core))
    assert c[-1]!=parent
    compile(c[-1],'startup','exec')
    return dest,c
def one(gpu):
    cfg=next(x for x in n.panel() if x['t']==2 and x['s']==160)
    for fast in [gpu==6,gpu==5]:
        folder,c=build(cfg,gpu,fast)
        if sys.argv[1]=='check':continue
        if not (folder/'timing.json').exists():
            with (folder/'timing.log').open('ab')as f:
                subprocess.run(c,cwd=n.B/'rpent',stdin=subprocess.DEVNULL,stdout=f,stderr=f,check=True,timeout=240)
    if sys.argv[1]=='check':return
    left,right=[D/str(gpu)/s for s in ('False','True')]
    x,y=[np.load(f/'arrays.npz')for f in (left,right)]
    a,b=[n.read(f/'timing.json')for f in (left,right)]
    cmp=dict(inputs=np.array_equal(x['inputs'],y['inputs']),states=np.array_equal(x['traj'],y['traj']),
             pictures=[u==v for u,v in zip(a['frames'],b['frames'])])
    n.save(D/str(gpu)/'pair.json',dict(**cmp,stats=[{k:v for k,v in u.items() if k!='frames'}for u in (a,b)]))
    print(gpu,cmp,flush=True)
if __name__=='__main__':
    assert sys.argv[1]in ('check','run')
    if sys.argv[1]=='run':
        from early189 import h
        assert h.curr()['name']=='pi187_rpent_timing'
    with ThreadPoolExecutor(2)as pool:list(pool.map(one,[5,6]))
    print('timing192',sys.argv[1],'ok')
