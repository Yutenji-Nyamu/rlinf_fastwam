"""Run the same release checks on fast and careful, and retry only mismatched teaching traces."""
from pathlib import Path
import sys,os,json,gc,contextlib,io
H=Path(__file__).resolve().parent
D=H/'near155'
read=lambda x:json.loads(x.read_bytes())
if sys.argv[1] in ('start','check'):
    from concurrent.futures import ThreadPoolExecutor
    import runmaterial147 as host
    D.mkdir(exist_ok=True)
    host.env['PYTHONPATH']=str(H.parent/'eval152')+':'+host.env['PYTHONPATH']
    with ThreadPoolExecutor(4)as pool:
        assert list(pool.map(lambda i:host.call('near155.py',str(i),'4'),range(4)))==[0]*4
    for s in set(p.name.split('-')[0]for p in D.glob('*-part*.json')):
        rec={}
        for p in sorted(D.glob(s+'-part*.json')):rec.update(read(p))
        (D/f'{s}.json').write_text(json.dumps(rec))
    sys.exit()
import numpy as np
from teachers155 import api,replay,measure,retime,save
def stretch(q,e,track,extra_left,extra_right):
    out=[];ev={};last=0
    for key,(first,end) in sorted(e.items(),key=lambda kv:kv[1][0]):
        start=first-1
        out.extend(range(last,start));entry=len(out)+1
        if key in ('pick','align'):
            tcp,obj,handle=track[:3]
            d=np.linalg.norm(tcp[:,:3]-obj[:,:3],axis=1) if key=='pick'else np.linalg.norm(tcp[:,3:6]-handle,axis=1)
            keep=np.flatnonzero(d[start:end]<=.098)
            a=start+int(keep[0]);n=end-a
            k=n+(extra_left if key=='pick' else extra_right)
            u=np.linspace(0,1,k);ease=.85*(n-1)/max(1,abs(n-k))
            out.extend(range(start,a))
            out.extend(a+(n-1)*u-(n-k)*min(.8,ease)*np.sin(2*np.pi*u)/(2*np.pi))
        else:out.extend(range(start,end))
        ev[key]=[entry,len(out)];last=end
    out=np.r_[out,np.arange(last,len(q))]
    assert min(np.diff(out))>0
    v=np.stack([np.interp(out,np.arange(len(q)),col)for col in q.T],1)
    return v,ev,out
def trial(sim,s):
    res={}
    with np.load(H/f'variants152/{s}-normal.npz')as z:
        q=z['commands'];e=json.loads(str(z['events']))
    state=replay(sim,s,q);b=measure(state,q,e)
    tip=state[0][e['release'][0]-1,:3]
    plans=[(5,8),(4,8),(6,10),(9,7),(3,12),(8,6),(10,4),(2,7),(11,6),(1,13),(12,11),(7,9),(2,3),(3,3),(1,4),(1,1)]
    for j,(left,right)in list(enumerate(plans))[int(sys.argv[2])::4]:
        if (D/f'{s}.found').exists():break
        k='carefulNear'+str(j)
        v,h,w=stretch(q,e,state,left,right)
        a=replay(sim,s,v);r=measure(a,v,h)
        res[k]=r
        if not (r['success']and r['stable']):continue
        save(D,s,k,r,v,h,w,*a[:2])
        if r['release_xy']>b['release_xy']+5 or abs(r['release_z']-b['release_z'])>=10:continue
        if np.linalg.norm(a[0][h['release'][0]-1,:3]-tip)>.012:continue
        if min(r[t+'_near']-b[t+'_near']for t in ('item','handle'))<=0:continue
        if (a[1][h['across'][0]-1:h['release'][0],6]==3).all():(D/f'{s}.found').touch()
    return res

sim=api()
for rec in read(H/'choices155.json')['choices']:
    if rec['style']!='careful' or (abs(rec['delta']['release_z'])<10 and rec['delta']['release_xy']<=5 and rec['release_tcp_mm']<=12):continue
    seed=rec['seed']
    with contextlib.redirect_stdout(io.StringIO()):res=trial(sim,seed)
    (D/f'{seed}-part{sys.argv[2]}.json').write_text(json.dumps(res))
    print(seed,[(k,v['n'],v['stable'],v['release_xy'],v['release_z'])for k,v in res.items()],flush=True)
os._exit(0)
