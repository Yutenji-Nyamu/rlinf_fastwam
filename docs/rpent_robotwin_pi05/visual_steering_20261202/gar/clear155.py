"""Extra pass for objects that slip on the way down. Finish at the original pose before release."""
from pathlib import Path
import sys,json,os,contextlib,io,time,gc
H=Path(__file__).resolve().parent
D=H/'clear155'
read=lambda p:json.loads(p.read_bytes())
if sys.argv[1]in ('start','check'):
    from concurrent.futures import ThreadPoolExecutor
    import runmaterial147 as host
    D.mkdir(exist_ok=True)
    host.env['PYTHONPATH']=str(H.parent/'eval152')+':'+host.env['PYTHONPATH']
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(lambda i:host.call('clear155.py',str(i),'4'),range(4)))==[0]*4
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
    x=np.arange(1,len(q)+1)
    lo,hi=e['lift']
    a,b=e['across']
    for j,(begin,end,amp)in enumerate([(.04,.67,.78),(.07,.76,.60),(.10,.86,.54),(.09,.72,.46),(.17,.85,.66),(.04,.73,.39),(.12,.60,.33),(.09,.92,.29)]):
        # Restore the normal approach before passing the far rim of the cabinet.
        start=a+(b-a)*begin; finish=a+(b-a)*end
        w=amp*(1-pulse(np.clip((x-start)/(finish-start),0.,1.)))
        v=q.copy()
        v[:,:6]+=(old[:,:6]-q[:,:6])*w[:,None]
        assert np.array_equal(v[b-1:],q[b-1:]) and np.array_equal(v[:lo-1],q[:lo-1])
        name='clear'+str(j)
        if check(name,v,e,x-1) and qualified(out[name],base):break
    return out
def qualified(r,b):
    return r['success'] and r['stable'] and r['z']>b['z']+20 and abs(r['release_z']-b['release_z'])<10 and r['release_xy']<=b['release_xy']+5
if __name__=='__main__':
    sim=api()
    rows=read(H/'frames152/manifest.json')
    bank={r['seed']:r['path']for r in rows if r['style']=='lift_high'}
    keys=[53,105,144]+[s for s in sorted(bank)if s not in (53,105,144)]
    assert set(keys)==set(bank) and len(keys)==34
    for s in keys[int(sys.argv[2])::int(sys.argv[3])]:
        f=D/f'{s}.json'
        if f.exists():continue
        t=H/f'teachers155/{s}.json';b=H/f'bridge155/{s}.json'
        if not t.exists():continue
        orig=read(t); candidates=orig|read(b)
        h=H/f'land155/{s}.json'
        if h.exists():candidates.update(read(h))
        if any(qualified(r,orig['normal']) for k,r in candidates.items() if k.startswith(('bridge','lift_high','land'))):continue
        with contextlib.redirect_stdout(io.StringIO()):out=worker(sim,s,bank[s])
        f.write_text(json.dumps(out))
        print(s,{n:[v['n'],v['z'],v['release_xy'],v['release_z']]if v['success']and v['stable']else 'miss'for n,v in out.items()},flush=True)
        gc.collect()
    os._exit(0)
