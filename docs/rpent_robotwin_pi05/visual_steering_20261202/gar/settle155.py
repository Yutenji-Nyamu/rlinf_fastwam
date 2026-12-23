"""Extra pass for objects that slip on the way down. Finish at the original pose before release."""
from pathlib import Path
import sys,json,os,contextlib,io,time,gc
H=Path(__file__).resolve().parent
D=H/'settle155'
read=lambda p:json.loads(p.read_bytes())
if sys.argv[1]in ('start','check'):
    from concurrent.futures import ThreadPoolExecutor
    import runmaterial147 as host
    D.mkdir(exist_ok=True)
    host.env['PYTHONPATH']=str(H.parent/'eval152')+':'+host.env['PYTHONPATH']
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(lambda i:host.call('settle155.py',str(i),'4'),range(4)))==[0]*4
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
    a,b=e['across'];lo=e['lift'][0]
    from planner119 import Arm
    arm=Arm(sim['restore'](s).task.robot,'left')
    x=np.arange(len(q))
    for j,(ratio,extra,amp)in enumerate([(.5,22,1.36),(.51,24,1.49),(.53,26,1.57),(.56,27,1.46),(.56,26,1.33),(.51,31,1.69),(.54,19,1.52),(.55,21,1.62),(.5,28,1.55),(.50,31,1.45)]):
        # Give the object a longer high passage before the drawer, then follow the original end of transfer exactly.
        i=a-1;end=i+round((b-i)*ratio)
        n=end-i+extra
        clock=np.r_[x[:i],np.linspace(i,end,n+1),x[end+1:]]
        w=amp*(1-pulse(np.clip((np.arange(len(clock))-i-.18*n)/(.82*n),0.,1.)))
        v=np.stack([np.interp(clock,x,col)for col in q.T],1)
        delta=np.stack([np.interp(clock,x,col)for col in (old[:,:6]-q[:,:6]).T],1)
        v[:,:6]+=delta*w[:,None]
        ev={k:[t+extra if t>=b else t for t in r] for k,r in e.items()}
        assert np.array_equal(v[b-1+extra:],q[b-1:]) and np.array_equal(v[:lo-1],q[:lo-1])
        if np.abs(np.diff(v[lo-1:end+extra,:6],axis=0)).max()>.3:continue
        if not np.isfinite(v).all() or (v[lo-1:end+extra,:6]<arm.lo).any() or (v[lo-1:end+extra,:6]>arm.hi).any():continue
        name='settle'+str(j)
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
        if any(qualified(r,orig['normal']) for k,r in candidates.items() if k.startswith(('bridge','lift_high','land','clear','crest','climb'))):continue
        with contextlib.redirect_stdout(io.StringIO()):out=worker(sim,s,bank[s])
        f.write_text(json.dumps(out))
        print(s,{n:[v['n'],v['z'],v['release_xy'],v['release_z']]if v['success']and v['stable']else 'miss'for n,v in out.items()},flush=True)
        gc.collect()
    os._exit(0)
