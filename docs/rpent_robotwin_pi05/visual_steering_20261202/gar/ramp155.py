"""Extra pass for objects that slip on the way down. Finish at the original pose before release."""
from pathlib import Path
import sys,json,os,contextlib,io,time,gc
H=Path(__file__).resolve().parent
D=H/'ramp155'
read=lambda p:json.loads(p.read_bytes())
if sys.argv[1]in ('start','check'):
    from concurrent.futures import ThreadPoolExecutor
    import runmaterial147 as host
    D.mkdir(exist_ok=True)
    host.env['PYTHONPATH']=str(H.parent/'eval152')+':'+host.env['PYTHONPATH']
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(lambda i:host.call('ramp155.py',str(i),'4'),range(4)))==[0]*4
    sys.exit()
import numpy as np
from teachers155 import replay,measure,save,pulse,api,retime

def load(p):
    with np.load(p)as z:return z['commands'],json.loads(str(z['events']))
def worker(sim,s,path):
    q,e=load(H/f'variants152/{s}-normal.npz')
    old,_=load(H/path)
    orig=replay(sim,s,q);base=measure(orig,q,e)
    out={}
    def check(name,v,ev,t):
        a=replay(sim,s,v)
        r=measure(a,v,ev)
        out[name]=r
        if not r['success'] or not r['stable']:return False
        save(D,s,name,r,v,ev,t,*a[:2])
        return True
    a,b=e['across'];lo,hi=e['lift']
    from planner119 import Arm
    arm=Arm(sim['restore'](s).task.robot,'left')
    x=np.arange(len(q))
    for j,(extra_up,ratio,extra,amp) in enumerate([(0,.5,31,1.48),(0,.5,32,1.5),(0,.5,33,1.49),(9,.52,18,1.65),(14,.58,18,1.85),(7,.57,20,1.55),(4,.59,16,1.65),
            (10,.62,15,1.72),(6,.49,25,2.),(9,.55,20,1.9),(15,.6,22,2.)]):
        # Increase time to reach the carry instead of starting with a loaded high-acceleration lift.
        i=a-1;end=i+round((b-i)*ratio);k=lo-1
        n=end-i+extra
        clock=np.r_[x[:k],np.linspace(k,hi-1,hi-k+extra_up),x[hi:i],np.linspace(i,end,n+1),x[end+1:]]
        w=amp*(1-pulse(np.clip((np.arange(len(clock))-extra_up-i-.18*n)/(.82*n),0.,1.)))
        v=np.stack([np.interp(clock,x,col)for col in q.T],1)
        delta=np.stack([np.interp(clock,x,col)for col in (old[:,:6]-q[:,:6]).T],1)
        v[:,:6]+=delta*w[:,None]
        ev={label:[t+extra_up*(t>=hi)+extra*(t>=b) for t in r] for label,r in e.items()}
        assert np.array_equal(v[b-1+extra+extra_up:],q[b-1:]) and np.array_equal(v[:lo-1],q[:lo-1])
        moving=v[k:end+extra+extra_up,:6]
        if np.abs(np.diff(moving,axis=0)).max()>.3 or (moving<arm.lo).any() or (moving>arm.hi).any():continue
        name='ramp'+str(j)
        if check(name,v,ev,clock) and qualified(out[name],base):break
    return out
def qualified(r,b):
    return r['success'] and r['stable'] and r['z']>b['z']+20 and abs(r['release_z']-b['release_z'])<10 and r['release_xy']<=b['release_xy']+5
if __name__=='__main__':
    sim=api()
    rows=read(H/'frames152/manifest.json')
    bank={r['seed']:r['path']for r in rows if r['style']=='lift_high'}
    keys=sorted(bank)
    assert set(keys)==set(bank) and len(keys)==34
    for s in keys[int(sys.argv[2])::int(sys.argv[3])]:
        f=D/f'{s}.json'
        if f.exists():continue
        t=H/f'teachers155/{s}.json';b=H/f'bridge155/{s}.json'
        if not t.exists():continue
        orig=read(t); candidates=orig|read(b)
        h=H/f'land155/{s}.json'
        if h.exists():candidates.update(read(h))
        h=H/f'clear155/{s}.json'
        if h.exists():candidates.update(read(h))
        h=H/f'crest155/{s}.json'
        if h.exists():candidates.update(read(h))
        h=H/f'climb155/{s}.json'
        if h.exists():candidates.update(read(h))
        h=H/f'settle155/{s}.json'
        if h.exists():candidates.update(read(h))
        if any(qualified(r,orig['normal']) for k,r in candidates.items() if k.startswith(('bridge','lift_high','land','clear','crest','climb','settle'))):continue
        with contextlib.redirect_stdout(io.StringIO()):out=worker(sim,s,bank[s])
        f.write_text(json.dumps(out))
        print(s,{n:[v['n'],v['z'],v['release_xy'],v['release_z']]if v['success']and v['stable']else 'miss'for n,v in out.items()},flush=True)
        gc.collect()
    os._exit(0)
