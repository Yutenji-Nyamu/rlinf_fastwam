"""One prompt, same real pre-action image, two different physics-checked next windows.
Each window can be drawn independently. Never attach a style or a route label."""
from pathlib import Path
import json, os, sys, time, gc, contextlib, io, hashlib
H=Path(__file__).resolve().parent
if sys.argv[1]in ('check','start'):
    from concurrent.futures import ThreadPoolExecutor
    import runmaterial147 as host
    host.env['PYTHONPATH']=str(H.parent/'eval152')+':'+host.env['PYTHONPATH']
    with ThreadPoolExecutor(4)as pool:
        assert list(pool.map(lambda i:host.call('refine154.py',str(i),'4'),range(4)))==[0]*4
    sys.exit()
import numpy as np
from cabinet_preview75 import api
from pairs151 import shift
from retime151 import remap
OUT=H/'refine154'
OUT.mkdir(exist_ok=True)
V=H/'frames152'
meta=json.loads((V/'manifest.json').read_bytes())
def records():
    rng=np.random.default_rng(154)
    hi=[r for r in meta if r['style']=='lift_high']
    rng.shuffle(hi)
    for j,r in enumerate(hi):
        yield r,'carry'
        if j<18:yield r,'grasp'
        if 8<=j<26:yield r,'handle'
        if j>=16:yield r,'place'
    for r in meta:
        if r.get('tag')=='regrasp':yield r,'retreat'
def plan(r,part,scale):
    with np.load(H/r['path'])as z:
        q=(np.concatenate([z['past'],z['tape']]) if part=='retreat' else z['commands']).astype(np.float64)
    ev=r.get('events',{})
    seed=r['seed']
    rng=np.random.default_rng([154,seed])
    target=None
    def wave(a,b):
        t=np.clip((np.arange(1,len(q)+1)-a)/(b-a),0,1)
        return .5-.5*np.cos(t*np.pi)
    if part in ('grasp','carry'):
        with np.load(H/'retimeinput151.npz')as z:base=z[str(r['episode'])]
        if part=='carry':
            a,b=ev['lift'];cols=0
            tapes=(base[:min(len(q),len(base))]+(q[:min(len(q),len(base))]-base[:min(len(q),len(base))])*(1-scale),q)
            target=[b]
        else:
            a,b=ev['approach'];cols=0
            rotation=(4.5+rng.uniform(0,2))*scale
            tapes=[shift(base,ev,d*rotation)for d in (-1,1)]
            target=[b,ev['pick'][1]]
    else:
        if part=='handle':
            a,b=ev['front'];c=ev['align'][1]
            amp=rng.uniform(3.5,5.0)*scale
            cols=7;joint=12
        elif part=='place':
            a,b=ev['place'];c=ev['release'][1]+5
            amp=rng.uniform(.85,1.7)*scale
            cols=0;joint=0
        elif part=='retreat':
            a,b,c=r['cut']+5,r['cut']+24,r['cut']+50
            amp=rng.uniform(4,6)*scale
            cols=0;joint=0
        d=wave(a,b)-wave(b,c)
        if part=='place':d=wave(a,b)
        delta=np.deg2rad(amp)*d
        tapes=[q.copy(),q.copy()]
        for sign,tape in zip((-1,1),tapes):
            if seed==223 and part=='handle' and sign==-1:
                tape[:,joint]-=np.deg2rad(amp*.7)*d
            else:tape[:,joint]+=sign*delta
        target=[b]
    choices=[t for t in r['starts'] if t<=a and 0<b-t<=50]
    if part=='retreat':choices=[r['cut']]
    if part=='grasp':choices=[0]
    t=max(choices)
    assert np.array_equal(tapes[0][:t],tapes[1][:t]) and np.array_equal(tapes[0][:t],q[:t])
    return t,cols,[v for v in target if 0<v-t<=50 and v<=r['stop']],tapes
def replay(sim,r,t,tape):
    ep=sim['restore'](r['seed']);task=ep.task
    def state():return ep.env._robot_state(ep.sub)['qpos_target14'].copy()
    st=[state()]
    for i,a in enumerate(tape,1):
        task.take_action(a.copy(),action_type='qpos')
        if i<=t+50:st.append(state())
        if task.eval_success:break
    ok=bool(task.eval_success)
    for _ in range(200):task.scene.step()
    return np.asarray(st,np.float32),[i,ok,bool(task.check_success())]
def generate(sim,r,part):
    name=f"{r['seed']}-{part}"
    if (OUT/(name+'.json')).exists():
        if name!='223-handle' or json.loads((OUT/(name+'.json')).read_bytes())['valid']:return
        (OUT/(name+'.attempt2')).write_bytes((OUT/(name+'.json')).read_bytes())
    tried=[]
    for scale in ([.7,.5,.35,.22]if part=='carry' else [1.,.7,.45]):
        t,cols,targets,tapes=plan(r,part,scale)
        with contextlib.redirect_stdout(io.StringIO()):pair=[replay(sim,r,t,q) for q in tapes]
        gc.collect()
        ok=[x[1]for x in pair]
        tried.append([scale,ok])
        if not all(x[1]and x[2]for x in ok):continue
        l=min(50,min(len(x[0])for x in pair)-t-1,r['stop']-t)
        idx=[n-t-1 for n in targets if 0<n-t<=l]
        if not idx:continue
        q=np.load(V/(r['key']+'-q.npy'),mmap_mode='r')
        for st,_ in pair:assert np.array_equal(st[t],q[t]),(name,t,float(np.abs(st[t]-q[t]).max()))
        y=np.stack([st[t+1:t+1+l]for st,_ in pair])
        diff=np.rad2deg(np.abs(y[1,:,cols:cols+6]-y[0,:,cols:cols+6])).max(axis=1)
        delta=float(diff[idx].max())
        changed=int((diff>.5).sum())
        if delta<1.0 or changed<5:continue
        x=np.load(V/(r['key']+'-rgb.npy'),mmap_mode='r')[r['starts'].index(t)]
        assert x.shape==(3,240,320,3)
        mask=np.zeros((l,14),bool)
        mask[idx,cols:cols+6]=True
        assert np.all(np.isfinite(y)) and np.any(y[0][mask]!=y[1][mask])
        item=dict(name=name,seed=r['seed'],stage=part,key=r['key'],start=t,steps=l,events=[i+1 for i in idx],
            offset=cols,valid=True,goal_deg=delta,affected=changed,attempts=tried,text=r['text'])
        np.savez_compressed(OUT/(name+'.npz'),rgb=x,state=q[t],actions=y,mask=mask)
        break
    else:item=dict(name=name,seed=r['seed'],stage=part,valid=False,attempts=tried)
    (OUT/(name+'.json')).write_text(json.dumps(item))
    print(name,item['valid'],round(item.get('goal_deg',0),2),flush=True)
if __name__=='__main__':
    sim=api()
    for r,part in [(r,k)for r,k in records() if (r["seed"],k)in [(8,"handle"),(223,"handle"),(294,"carry"),(234,"carry")]][int(sys.argv[2])::int(sys.argv[3])]:
        generate(sim,r,part)
    os._exit(0)
