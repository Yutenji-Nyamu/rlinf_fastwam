"""Read-only audit of actual GAR174 sampler and alternative cache publication order."""
from build174 import T,W,J,M,read,write
import numpy as np,sys,os,time
sys.path.insert(0,str(T))
import train142 as tr,style_data152 as ds,guide174 as guide
from omegaconf import OmegaConf
def run():
    cfg=OmegaConf.load(sorted(J.glob('launches/*/size_ranking.yaml'))[-1])
    assert cfg.actor.seed==1000 and cfg.actor.global_batch_size==32 and not cfg.actor.fill159
    D=ds.metadata(cfg)
    c,n=D.catalog
    ch=ds.channel_index(D)
    phase=0
    slots=np.load(W/'active/32-0/slots.npy')
    reps=read(W/'active/32-0/map.json')['slots']
    hist=[read(J/f'train143-{r}.json')for r in [0,1]]
    count=min(h['step'] for h in hist)
    assert count<33500
    N=33500
    samples=np.zeros((11,9),int)
    accept=np.zeros(3,int);anchor=far=0
    visits=np.zeros(reps,int)
    record=[];cold=0
    checks=[]
    for step in range(N):
        keys=np.array([D.index(i) for i in range(step*32,step*32+32)])
        slots32=slots[keys]
        assert min(slots32)>=0
        missed=bool((visits[slots32]==0).any())
        cold+=int(missed)
        np.add.at(visits,slots32,1)
        if step<count:
            for r in range(2):
                keys16=keys[r::2]
                known=guide.targets(D.catalog,keys16,cfg.actor.seed,r,step)[:,:,[0,7,6,13]]
                x=c[keys16]
                assert np.all(known[x==2])
                assert not np.any((x==1)&(~known)&(((x==0)&known).any((1,2))[:,None,None]))
                anchor+=int((x==2).sum());far+=int((x[:,50:]==2).sum())
                accept+=np.bincount(x[known],minlength=3)
                k=known.sum((1,2))
                np.add.at(samples,(ch[keys16],k),1)
                if len(checks)<3:
                    for y,idx in enumerate(keys16):
                        if k[y]==3 and x[y].max()==2 and (x[y]==1).sum()>3 and len(checks)<3:
                            checks.append(dict(step=step,rank=r,offset=y,available=[[int(t+1),int(a),int(x[y,t,a]),int(known[y,t,a])]for t,a in np.argwhere(x[y]>0)]))
        if step+1 in [100,500,1316,count,5000,10000,20000,N]:
            record.append(dict(step=step+1,seen=int((visits>0).sum()),cold=cold))
            if step+1==count:
                assert all(h['step']==count for h in hist)
                assert np.array_equal(samples.sum(0),np.sum([h['hist']for h in hist],0))
                assert np.array_equal(samples.sum(1),np.sum([h['channels152']for h in hist],0))
                write(M/'round175/observed.json',dict(steps=count,bins=samples.tolist(),totals=accept.tolist(),anchor=anchor,far=far,matched=True,examples=checks))
            print(record[-1],flush=True)
    write(M/'round175/replay.json',dict(entries=reps,fill_batches=1316,steps=N,cold=cold,series=record))
if __name__=='__main__':run()
