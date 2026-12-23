"""Second pass. Increase air speed, keep both close phases, and add a high-to-normal bridge before placement."""
from pathlib import Path
import sys,json,os,contextlib,io,time,gc
H=Path(__file__).resolve().parent
D=H/'bridge155'
read=lambda p:json.loads(p.read_bytes())
if sys.argv[1]in ('start','check'):
    from concurrent.futures import ThreadPoolExecutor
    import runmaterial147 as host
    D.mkdir(exist_ok=True)
    host.env['PYTHONPATH']=str(H.parent/'eval152')+':'+host.env['PYTHONPATH']
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(lambda i:host.call('bridge155.py',str(i),'4'),range(4)))==[0]*4
    sys.exit()
import numpy as np
from teachers155 import replay,measure,save,pulse,api,retime

def descend(q,e,high,extra,scale):
    # Finish the height transition while still over the target. Preserve all original commands after it.
    a,b=e['across']
    n=int(.54*(b-a))
    i=a+n-1
    end=b-1
    k=end-i+extra
    t=np.arange(0.,len(q))
    w=np.r_[t[:i],np.linspace(i,end,k+1),t[b:]]
    v=np.stack([np.interp(w,t,col) for col in q.T],1)
    high_delta=np.stack([np.interp(w,t,col) for col in (high[:,:6]-q[:,:6]).T],1)
    v[:,:6]+=scale*high_delta*(1-pulse(np.clip((np.arange(len(w))-i)/k,0,1)))[:,None]
    new={key:[j+extra if j>=b else j for j in ev]for key,ev in e.items()}
    assert np.array_equal(v[b-1+extra:],q[b-1:]) and np.array_equal(v[:e['lift'][0]-1],q[:e['lift'][0]-1])
    return v,new,w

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
    check('air',*retime(q,e,orig,'fast',3))
    check('precise',*retime(q,e,orig,'careful',3))
    for j,(extra,scale)in enumerate([(10,1.),(15,.82),(20,.68),(24,.53)]):
        tag='bridge'+str(j)
        if check(tag,*descend(q,e,old,extra,scale)):
            r=out[tag]
            if r['z']>base['z']+22 and r['release_xy']<=base['release_xy']+5 and abs(r['release_z']-base['release_z'])<10:break
    return out
if __name__=='__main__':
    sim=api()
    rows=read(H/'frames152/manifest.json')
    bank={r['seed']:r['path']for r in rows if r['style']=='lift_high'}
    keys=[53,105,144]+[s for s in sorted(bank)if s not in (53,105,144)]
    assert set(keys)==set(bank) and len(keys)==34
    for s in keys[int(sys.argv[2])::int(sys.argv[3])]:
        f=D/f'{s}.json'
        if f.exists():continue
        with contextlib.redirect_stdout(io.StringIO()):out=worker(sim,s,bank[s])
        f.write_text(json.dumps(out))
        print(s,{n:[v['n'],v['z'],v['release_xy'],v['release_z']]if v['success']and v['stable']else 'miss'for n,v in out.items()},flush=True)
        gc.collect()
    os._exit(0)
