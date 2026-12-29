"""Score four styles early on the same fixed first observation. No simulator scores."""
from fields50_186 import *
def discover(y):
    assert y.shape==(160,20)
    r=decode(y).reshape(160,2,8)
    out=[]
    for i in (0,1):
        hand=r[:,i]
        close=np.flatnonzero(hand[:,7]<0)
        if not len(close) or close[0]<8:out.append(None);continue
        s=int(close[0])
        xyz=hand[:,:3]+.12*Rotation.from_quat(np.roll(hand[:,3:7],-1,axis=-1)).as_matrix()[:,:,0]
        speed=np.linalg.norm(np.diff(xyz[s-8:s+1],axis=0),axis=1).mean()
        stops=np.flatnonzero(hand[s:,7]>0)
        stop=s+int(stops[0]) if len(stops) else 160
        lift=(xyz[s:s+41,2].max()-xyz[s,2])*1000 if stop>=s+41 else None
        out.append(dict(close=s+1,approach_mm=float(1000*speed),lift_mm=None if lift is None else float(lift)))
    return out

def summary(rows):
    stats={}
    for key in ['all',0,1,2,3,4]:
        case=[v for v in rows if key=='all' or key==v['task']]
        stats[str(key)]=result=dict(n=len(case))
        for i,measure,sign in [(1,'close',-1),(2,'approach_mm',-1),(3,'lift_mm',1)]:
            paired=[]
            for v in case:
                normal,other=v['styles'][0],v['styles'][i]
                for a,b in zip(normal,other):
                    if a and b and a[measure]!=None and b[measure]!=None:
                        paired.append(b[measure]-a[measure])
            result[measure]=dict(valid_hands=len(paired),direction=sum(z*sign>0 for z in paired),
                median_delta=float(np.median(paired)) if paired else None)
    return stats

def run(mode):
    assert mode in ('test','final') and not torch.cuda.is_available()
    torch.set_num_threads(5)
    torch.set_num_interop_threads(1)
    d=BASE/('extension-base' if mode=='test' else 'run')
    if mode=='final':
        while not (d/'done.json').is_file():time.sleep(30)
    at=read(d/'latest.json')['step']
    assert mode!='final' or at==50000
    out=BASE/'style-first'/str(at)
    out.mkdir(exist_ok=True,parents=True)
    engine=Engine(BASE/'base',d/f'step-{at:06d}.pt',device='cpu')
    assert engine.step==at
    rows=[]
    for t,seed,src,x,info,fresh,passed in examples():
        if mode=='test' and len(rows)>t:continue
        with np.load(x/'tape.npz') as z:rgb,ee=z['images'][0],z['inputs16'][0]
        nonce=int.from_bytes(hashlib.sha256(f"{info['task']}:{seed}:1".encode()).digest()[:8],"big")%(2**63-1)
        noise=torch.randn(1,160,20,generator=torch.Generator().manual_seed(nonce)).numpy()
        texts=['Style: '+s+'. '+info['text'] for s in ['normal','fast','careful','lift_high']]
        y=engine.predict(np.repeat(rgb[None],4,0),np.repeat(ee.reshape(1,16),4,0),texts,np.repeat(noise,4,0))
        assert np.isfinite(y).all()
        rows.append(dict(task=t,seed=seed,outside_pool=fresh,styles=[discover(c) for c in y]))
        np.savez_compressed(out/f'{t}-{seed}.npz',raw=y)
        if len(rows)%12==1:print('first',len(rows),time.time(),flush=True)
        if len(rows)%48==0:(out/'partial.json').write_text(json.dumps(summary(rows),allow_nan=False))
    assert len(rows)==(5 if mode=='test' else 240)
    (out/'rows.json').write_text(json.dumps(rows,allow_nan=False))
    doc=dict(step=at,outputs=len(rows)*4,groups=summary(rows))
    (out/'done.json').write_text(json.dumps(doc,allow_nan=False))
    print(doc['outputs'],doc['groups']['all'],flush=True)
if __name__=='__main__':run(sys.argv[1])
