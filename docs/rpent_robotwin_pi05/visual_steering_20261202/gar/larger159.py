"""Replay the actual index and mask logic on CPU. No training, image access, or queue edits."""
import os,sys,time,shutil,subprocess,collections,itertools
from plan158 import D,M,G,read,write
import numpy as np
P=G/'preview159'
def prepare():
    P.mkdir(exist_ok=True)
    for f in (G/'train152').iterdir():
        if f.suffix not in ('.py','.json'):continue
        if f.name=='train142.py':
            text=f.read_text().replace("a.gar_parent=str(jobs/'gar143-one/checkpoints/global_step_48000')","a.gar_parent=str(raw)").replace("def main(mode):","def main(mode):\n    raise RuntimeError('CPU dataset and mask check only')")
            write(P/f.name,text)
        elif f.name=='style_data152.py':shutil.copy2(M/'style_data159.py',P/f.name)
        elif f.name=='train142_data.py':write(P/f.name,f.read_text().replace('global_batch==32','global_batch in (32,64)'))
        else:shutil.copy2(f,P/f.name)
def count(part):
    start,stop=part
    cache={}
    T=np.zeros(len(bank.priority),dtype=np.int32);n=np.zeros(5,dtype=np.int64); requested=0
    for step in range(start,stop):
        ids=np.asarray([bank.index(step*64+k)for k in range(64)],int)
        part=step//25000
        if part not in cache:cache[part]=np.load(G/'handoff159'/'planning'/f'64-{part}'/'slots.npy')
        assert np.all(cache[part][ids]>=0)
        np.add.at(T,ids,1)
        for rank in (0,1):
            frag=ids[rank::2]
            mask=targets(bank.priority,frag,cfg.actor.seed,rank,step)
            ref=bank.priority[frag]==0
            assert not (ref&~mask).any()
            assert not (mask&(bank.priority[frag]>4)).any()
            which=channel[frag]==10
            n+=np.bincount(mask[which][:,:,[0,6,7,13]].sum(axis=(1,2)),minlength=5)
    return T,n
def check():
    import multiprocessing as mp
    sys.path.insert(0,str(P))
    import train142 as tr,style_data152 as ds
    from gar_worker117 import targets as targetfn
    global bank,cfg,targets,channel
    _,cfg=tr.prepare('run')
    assert cfg.actor.gar_parent==read(G/'finished.json')['raw']
    targets=targetfn
    cfg.runner.max_steps=100000
    cfg.actor.global_batch_size=64
    bank=ds.metadata(cfg)
    channel=ds.channel_index(bank)
    report=read(M/'coverage158.json')
    assert len(bank.priority)==report['keys']+1092
    ids=np.asarray(bank.follow)
    assert len(ids)==report['follow']
    decision=np.zeros(len(bank.priority),dtype=bool)
    guided=decision.copy()
    for row in bank.route:
        samples=[]
        for pos,n,edge,num in row:
            ri=bank.pairs[pos-ds.NEW][0];r=bank.info[ri]
            q=np.load(D/'state'/(r['key']+'.npy'))
            decision[pos+edge:pos+edge+num]=True
            first=r['goals'][0]
            start=r['cut']
            valid=bank.lengths[pos-ds.BASE:pos-ds.BASE+n]
            tab=bank.priority[pos:pos+n]
            assert np.all(valid==np.minimum(50,r['stop']-np.array(r['starts'])))
            assert not (tab[np.arange(50)[None,:]>=valid[:,None]]<5).any()
            for i,goal in enumerate(r['guide']):
                if not goal:continue
                guided[pos+i]=True
                assert (tab[i]==0).sum()==6
                loc=goal-start-i-1
                assert (tab[i,loc,r['col']:r['col']+6]==0).all()
                if edge<=i<edge+num:assert goal==first
            samples.append(q[first,r['col']:r['col']+6])
        assert all(not np.array_equal(x,y)for x,y in itertools.combinations(samples,2))
    assert decision.sum()==report['decision'] and not (decision&~guided).any()
    off=500*64
    rows=[bank.index(off+k)for k in range(192)]
    bank.start=off
    assert rows==[bank.index(k)for k in range(192)]
    bank.start=0
    assert all(int(i)>=ds.RAW for i in bank.focus)
    for w in [32,64]:
        cfg.actor.global_batch_size=w
        other=ds.metadata(cfg)
        assert len(other)==100000*w
        for step in ds.edges(w)[:-1]:
            off=step*w
            ids2=[other.index(off+k)for k in range(w*4)]
            other.start=off
            assert ids2==[other.index(k) for k in range(w*4)]
            other.start=0
        del other
    cfg.actor.global_batch_size=64
    print('verified',len(ids),decision.sum(),guided.sum(),flush=True)
    with mp.get_context('fork').Pool(8)as pool:
        parts=pool.map(count,[(i,i+12500)for i in range(0,100000,12500)])
    seen,hist=map(sum,zip(*parts))
    assert seen.sum()==6400000
    cats=np.bincount(channel,weights=seen).astype(int)
    stages=collections.defaultdict(collections.Counter)
    for row in bank.route:
        for pos,n,edge,num in row:
            r=bank.info[bank.pairs[pos-ds.NEW][0]]
            u=seen[pos:pos+n];v=u[edge:edge+num]
            stages[r['stage']].update(draws=int(u.sum()),hit=int((u>0).sum()),decisions=int(v.sum()),decision_seen=int((v>0).sum()),n=len(v),routes=1)
    out=dict(steps=100000,batch=64,rate=ds.FOLLOW_RATE,decision_part=ds.DECISION_RATE,draws=int(seen.sum()),
             normal=int(cats[:2].sum()),fast=int(cats[2:4].sum()),careful=int(cats[4:6].sum()),lift_high=int(cats[6:8].sum()),
             recovery=int(cats[8:10].sum()),follow=int(cats[10]),per_stage=stages,protected=int(seen[guided].sum()),
             chosen=int(seen[decision].sum()),mandatory_keys=int(guided.sum()),decisions=int(decision.sum()),
             lost=0,route_windows=len(ids),route_hit=int((seen[ids]>0).sum()),decision_hit=int((seen[decision]>0).sum()),
             follow_hist=hist.tolist(),starts=116079,legacy_added=1092,resume=192,channels=cats.tolist())
    assert hist.sum()==out['follow']
    write(M/'larger159.json',out);print(out,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='count':check()
    else:
        from run152 import PY,env,B
        assert (P/'style_data152.py').read_bytes()==(M/'style_data159.py').read_bytes()
        for i in range(240):
            if (D/'manifest159.json').is_file():break
            time.sleep(4)
        subprocess.run([PY,'-Bu',__file__,'count'],cwd=B,env=dict(env(P),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),check=True)
