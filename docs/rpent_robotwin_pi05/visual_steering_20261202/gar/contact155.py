"""Run the same release checks on fast and careful, and retry only mismatched teaching traces."""
from pathlib import Path
import sys,os,json,gc,contextlib,io
H=Path(__file__).resolve().parent
D=H/'contact155'
read=lambda x:json.loads(x.read_bytes())
if sys.argv[1] in ('start','check'):
    from concurrent.futures import ThreadPoolExecutor
    import runmaterial147 as host
    D.mkdir(exist_ok=True)
    host.env['PYTHONPATH']=str(H.parent/'eval152')+':'+host.env['PYTHONPATH']
    with ThreadPoolExecutor(4)as pool:
        assert list(pool.map(lambda i:host.call('contact155.py',str(i),'4'),range(4)))==[0]*4
    for s in set(p.name.split('-')[0]for p in D.glob('*-part*.json')):
        rec={}
        for p in sorted(D.glob(s+'-part*.json')):rec.update(read(p))
        (D/f'{s}.json').write_text(json.dumps(rec))
    sys.exit()
import numpy as np
from teachers155 import api,replay,measure,retime,save
def region(q,e,track,mode,level,keep):
    v,h,w=retime(q,e,track,mode,level)
    clock=[];events={}
    for key,(i,j) in sorted(h.items(),key=lambda kv:kv[1][0]):
        if key in keep:
            a,b=e[key];repl=np.arange(a-1,b)
            clock.append((i-1,j,repl))
    w=w.copy()
    for first,last,cut in reversed(clock):
        w=np.r_[w[:first],cut,w[last:]]
    for key,(i,j) in e.items():
        events[key]=[1+int(np.searchsorted(w,i-1)),int(np.searchsorted(w,j-1,side='right'))]
    v=np.array([np.interp(w,np.arange(len(q)),col)for col in q.T]).T
    assert min(np.diff(w))>0
    return v,events,w
def trial(sim,s):
    result={}
    with np.load(H/f'variants152/{s}-normal.npz')as z:q=z['commands'];e=json.loads(str(z['events']))
    track=replay(sim,s,q);r=measure(track,q,e)
    for j,(level,keep) in list(enumerate([(0,['place']),(3,['place']),(1,['place']),(2,['place']),(2,[]),(0,['pick']),(3,['align']),(1,['pick'])]))[int(sys.argv[2])::4]:
        k='carefulHold'+str(j)
        v,h,w=region(q,e,track,'careful',level,keep)
        state=replay(sim,s,v);m=measure(state,v,h)
        result[k]=m
        if m['success'] and m['stable']:save(D,s,k,m,v,h,w,*state[:2])
    return result
sim=api()
for rec in read(H/'choices155.json')['choices']:
    if rec['style']!='careful' or (abs(rec['delta']['release_z'])<10 and rec['delta']['release_xy']<=5 and rec['release_tcp_mm']<=12):continue
    seed=rec['seed']
    with contextlib.redirect_stdout(io.StringIO()):res=trial(sim,seed)
    (D/f'{seed}-part{sys.argv[2]}.json').write_text(json.dumps(res))
    print(seed,[(k,v['n'],v['stable'],v['release_xy'],v['release_z'])for k,v in res.items()],flush=True)
os._exit(0)
