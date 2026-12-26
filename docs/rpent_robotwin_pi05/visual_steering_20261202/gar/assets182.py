"""Build an incremental, path-free ledger of the 4 new tasks. Record only physically accepted episodes."""
from pathlib import Path
from collections import Counter
import json,hashlib,os,sys,time
import numpy as np
from frames182 import Pixels
from ordertext182 import paired
A=Path(__file__).resolve().parent
AUDIT=A/'proof182'
def read(p):return json.loads(p.read_bytes())
def save(p,x):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False))
    tmp.replace(p)
def digest(path):
    h=hashlib.sha256()
    with path.open('rb')as f:
        while chunk:=f.read(2**21):h.update(chunk)
    return h.hexdigest()
def inspect(r):
    key=r['key']
    d=A/'frames'/key
    info=read(d/'pass.json')
    n,cut,stop=r['n'],r['cut'],r['stop']
    assert r['control']==info['control']and info['frames']==info['n']==n and info['success']and info['stable']
    assert 0<=cut<stop<=n and max(info['qerr'],info['werr'])<1e-5
    paths=[d/x for x in ('rgb.zst','q.npy','execution.npz','views.npy','offsets.npy','pass.json')]
    stamp=[[p.stat().st_size,p.stat().st_mtime_ns]for p in paths]
    proof=AUDIT/(key+'.json')
    if proof.is_file():
        prev=read(proof)
        if prev['stamp']==stamp and prev['control']==r['control']:return prev['record']
    sha={p.name:digest(p)for p in paths}
    assert sha['rgb.zst']==info['sha256']
    frames=Pixels(d)
    signatures=np.load(d/'views.npy',allow_pickle=False)
    try:
        assert n==len(frames)==len(signatures) and np.all(np.diff(frames.ids)>0)
        for k in range(n):
            frame=frames[k]
            assert hashlib.blake2b(frame,digest_size=16).digest()==signatures[k].tobytes()
    finally:frames.close()
    with np.load(d/'execution.npz',allow_pickle=False)as z:
        assert np.array_equal(z['q'],np.load(d/'q.npy',allow_pickle=False))
        assert len(z['act'])==len(z['robot'])-1==len(z['extrinsic'])==len(z['w'])-1==len(z['q'])-1==n
        assert z['extrinsic'].shape[1]==len(z['intrinsic'])==3
        assert hashlib.sha256(z['act'].tobytes()).hexdigest()==r['control']
    text=paired(r)['text']
    item=dict(key=key,t=r['t'],task=r['task'],seed=r['seed'],style=r['style'],mode=r['mode'],
         controls=n,starts=stop-cut,cut=cut,stop=stop,views=3*n,spp=info.get('spp'),
         prompt_sha=hashlib.sha256(text.encode()).hexdigest(),changed_text=text!=r['text'],
         error=max(info['qerr'],info['werr']),prefix=info.get('reuse',0),bytes=sum(s[0]for s in stamp),sha256=sha)
    save(proof,dict(stamp=stamp,control=r['control'],record=item))
    return item
def run():
    os.nice(10)
    AUDIT.mkdir(exist_ok=True)
    rows=read(A/'study.json')['items']
    assert len({i['key']for i in rows})==len(rows)
    out=[];start=time.time()
    for row in rows:
        if (A/'frames'/row['key']/'pass.json').is_file():
            out.append(inspect(row))
            if len(out)%50==0:print('verified',len(out),round(time.time()-start,1),flush=True)
    by=[]
    for t in range(1,5):
        x=[v for v in out if v['t']==t]
        by.append(dict(t=t,n=len(x),goal=sum(r['t']==t for r in rows),
                       style=dict(Counter(r['style']for r in x)),starts=sum(v['starts']for v in x),
                       controls=sum(v['controls']for v in x),prefixes=sum(v['cut']for v in x),
                       reused=sum(v['prefix']for v in x),corrected_prompt=sum(v['changed_text']for v in x),
                       views=sum(v['views']for v in x),bytes=sum(v['bytes']for v in x),
                       spp=dict(Counter(str(v['spp'])for v in x)),max_abs=max((v['error']for v in x),default=None)))
    current=len(out)
    data=dict(episodes=current,goal=len(rows),by_task=by,starts=sum(x['starts']for x in by),
              controls=sum(x['controls']for x in by),views=sum(x['views']for x in by),
              gib=round(sum(x['bytes']for x in by)/2**30,3))
    if current==len(rows):
        assert data['controls']==443582
        assert data['views']==3*data['controls']
    save(A/'assets182.json',dict(**data,episodes_index=out))
    print('indexed',current,data['controls'],data['starts'],data['views'],data['gib'],round(time.time()-start,2))
if __name__=='__main__':run()
