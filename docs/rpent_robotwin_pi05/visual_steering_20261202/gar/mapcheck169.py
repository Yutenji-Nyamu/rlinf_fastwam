"""Materialize only the new sampler and its three feature maps. No GPU, optimizer, or job submission."""
from pathlib import Path
import sys, os, subprocess, importlib.util, hashlib, json
M=Path(__file__).resolve().parent
G=M.parent
P=G/'preview159'
T=G/'candidate169'
def variant(name,base,out,changes):
    source=base.read_text()
    for left,right in changes:
        assert source.count(left)==1
        source=source.replace(left,right)
    compile(source,str(out),'exec')
    out.write_text(source)
    mod=importlib.util.spec_from_file_location(name,out)
    result=importlib.util.module_from_spec(mod)
    mod.loader.exec_module(result)
    return result
def audit():
    import numpy as np, multiprocessing as mp
    global bank,decision,all_slots
    sys.path.insert(0,str(P))
    import train142 as tr
    from response159 import W,D,read
    _,cfg=tr.prepare('run')
    cfg.runner.max_steps=100000
    T.mkdir(exist_ok=True)
    base=P/'style_data152.py'
    assert base.read_bytes()==(G/'train159-32-12'/'style_data152.py').read_bytes()
    ds=variant('sampler169',base,T/'style_data152.py',[
        ('start+edge+pick(size,self.phase[start]+edge)','start+edge+int(rng.integers(size))')])
    maps=variant('maps169',M/'maps159.py',T/'maps169.py',[
        ("W=G/'handoff159'","W=G/'candidate169'"),
        ("if t==edge and (part-edge-r['seed'])%n>end-edge:include=True","if edge<=t<=end:include=True"),
        ("# A few three-frame decision regions have no fourth residue.","# Make every discriminating follow start available throughout a fresh B32 run.")])
    # The candidate sits outside review146. Keep the data roots of the original module.
    assert maps.W==T and maps.D==D and (T/'active').resolve()!=W/'active'
    bank=ds.metadata(cfg)
    assert bank.start==0 and bank.width==32
    decision=np.zeros(maps.N,bool)
    for rows in bank.route:
        for st,n,edge,num in rows:decision[st+edge:st+edge+num]=True
    assert decision.sum()==6503 and (bank.priority[decision]==0).sum()==6503*6
    all_slots=[];stats=[]
    for part in range(3):
        path=maps.plan(32,part,True)
        a=np.load(path/'slots.npy')
        old=np.load(W/f'active/32-{part}/slots.npy')
        order=np.load(path/'order.npy')
        assert np.all(a[decision]>=0) and np.array_equal((a>=0),(old>=0)|decision)
        prior=old>=0
        space=np.empty(old.max()+1,np.int32)
        space[old[prior]]=a[prior]
        assert np.array_equal(space[old[prior]],a[prior]) and len(np.unique(space))==len(space)
        assert np.array_equal(a[order],np.arange(len(order)))
        all_slots.append(a)
        meta=read(path/'map.json')
        stats.append(dict(part=part+1,slots=len(order),additional=int(len(order)-len(space)),gib=meta['gib'],sha256=meta['sha']))
    segments=[(i,x*32,y*32)for i,(x,y)in enumerate(zip(ds.edges(32),ds.edges(32)[1:]))]
    with mp.get_context('fork').Pool(3)as pool:
        for i,result in enumerate(pool.map(replay,segments)):stats[i].update(result)
    assert sum(row['sampled_focus']for row in stats)==351413
    summary=dict(batch=32,draws=3200000,starts=6503,parts=stats)
    (M/'mapcheck169.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary))
def replay(t):
    import numpy as np
    i,lo,hi=t
    ids=np.fromiter((bank.index(j)for j in range(lo,hi)),dtype='int32',count=hi-lo)
    focus=ids[decision[ids]]
    assert np.unique(focus).size==6503
    assert (all_slots[i][ids[ids>=33540]]>=0).all()
    return dict(sampled_focus=len(focus),seen=len(np.unique(focus)),local_misses=0)
if __name__=='__main__':
    if sys.argv[1]=='cpu':audit()
    else:
        from run152 import PY,env
        subprocess.run([PY,'-Bu',__file__,'cpu'],env=dict(env(P),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),check=True)
