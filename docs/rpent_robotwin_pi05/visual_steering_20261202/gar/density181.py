"""Offline experiment on the next 526 episodes. No model, optimizer or GPU."""
import os,sys,subprocess,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
M=HERE.parent
T=M.parent/'train174-32-12'
POOL=M/'round181order'

def distribution(ratio,kmax):
    import numpy as np
    p=ratio**np.arange(kmax)
    return np.r_[.10,.90*p/p.sum()]

def draw(rng,cells,n,prob):
    import numpy as np
    b,h,_=cells.shape
    k=len(prob)-1
    scores=rng.random(cells.shape,dtype='f')+cells
    scores[:,:,2:][cells[:,:,2:]==0]=-1
    scores[np.arange(h)>=n[:,None]]=-1
    scores=scores.reshape(b,-1)
    r=np.arange(b)[:,None]
    forced=(cells==2).any((1,2))
    budget=np.maximum(forced.astype(int),rng.choice(k+1,b,p=prob))
    top=np.argpartition(-scores,k-1,axis=1)[:,:k]
    top=top[r,np.argsort(-scores[r,top],axis=1)]
    mask=np.zeros_like(scores,bool)
    mask[r,top]=(np.arange(k)<budget[:,None])&(scores[r,top]>=0)
    mask=mask.reshape(cells.shape)
    assert mask[cells==2].all()
    return mask

def soft(mask,valid,peak=2,radius=4):
    import numpy as np
    # Temporal kernel, never accumulates on overlapping neighborhoods.
    extra=mask.astype('f')
    for t in range(1,radius+1):
        coeff=1-t/(radius+1)
        extra[:,t:]=np.maximum(extra[:,t:],mask[:,:-t]*coeff)
        extra[:,:-t]=np.maximum(extra[:,:-t],mask[:,t:]*coeff)
    return (1+(peak-1)*extra)*valid[:,:,None]

def run():
    import train142, numpy as np
    from omegaconf import OmegaConf
    sys.path.insert(0,str(POOL))
    import guide174 as g
    import style_data152 as ds
    from run152 import JOBS
    assert Path(g.__file__).parent==POOL
    cfg=ds.configure(OmegaConf.load(sorted((JOBS/'gar174-one/launches').glob('*/size_ranking.yaml'))[0]),POOL/'pool526')
    d=ds.metadata(cfg)
    # Uniformly space 3,000 real updates across the full schedule.
    ids=np.array([d.index(int(i)*32+j) for i in np.linspace(0,99999,3000,dtype=int) for j in range(32)])
    records=[]
    for h in (100,160):
        g.H=h
        c,n=g.catalog(d.rows,d.info,ds.prev.EVENTS)
        if h==100:
            assert np.array_equal(c,d.catalog[0]) and np.array_equal(n,d.catalog[1])
        before=c.copy()
        pos=ds.NEW;eligible=np.zeros(len(c),bool);miss=np.zeros(len(c),bool)
        for row in d.info:
            follow=row['style']=='follow'
            if follow:
                col=g.COLUMNS.index(row['col'])
                for j,t in enumerate(row['starts']):
                    dest=next((x-t-1 for x in row['goals'] if t<x<=min(t+h,row['stop'])),None)
                    if dest is None:continue
                    i=pos+j
                    eligible[i]=True
                    miss[i]=c[i,dest,col]!=2
                    # Only a genuine in-window event can displace a surrogate.
                    if miss[i]:
                        c[i][c[i]==2]=0
                        c[i,dest,col]=2
            pos+=len(row['starts'])*(1 if follow or row['style']=='recovery' else 2)
        assert pos==len(c)==160653
        for cap,decay,tab in [(8,.68,before)] if h==100 else [(8,.68,c),(20,.68,c),(20,.74,c),(20,.80,c)]:
            prob=distribution(decay,cap)
            rng=np.random.default_rng(181)
            cnt=np.zeros(cap+1,int)
            point=event=total=valid=0
            masses={}
            for x in np.array_split(ids,120):
                mask=draw(rng,tab[x],n[x],prob)
                ok=np.arange(h)<n[x,None]
                cnt+=np.bincount(mask.sum((1,2)),minlength=cap+1)
                total+=int(mask.sum());valid+=int(ok.sum())
                event+=int((mask&(tab[x]>0)).sum())
                point+=int((mask&(tab[x]==2)).sum())
                if cap==20 and decay==.74:
                    for peak,radius in [(4,0),(2,0),(2,2),(2,4),(2,8)]:
                        w=soft(mask,ok,peak,radius)
                        assert w[~ok].sum()==0 and (w[mask]==peak).all() and w.max()<=peak
                        dims=np.array([6,6,1,1])
                        base=14*ok.sum(1)
                        sums=(w*dims).sum((1,2))
                        slots=masses.setdefault(f"{peak}x_radius{radius}",[0.,0.])
                        slots[0]+=float(np.sum(1-base/sums))
                        slots[1]+=float(np.sum((w*mask*dims).sum((1,2))/sums))
            records.append(dict(h=h,cap=cap,ratio=decay,semantic_first=h==160,
               seen=len(ids),counts=cnt.tolist(),mean_points=total/len(ids),event_fraction=event/total,
               mean_valid=valid/len(ids),full=float((n[ids]==h).mean()),per100=100*total/valid,
               required=point,semantic_starts=int(eligible.sum()),surrogate_before=int(miss.sum()),
               weight_extra_and_point_mass={k:[t/len(ids)for t in v]for k,v in masses.items()}))
    print(json.dumps(records),flush=True)
    (HERE/'density181.json').write_text(json.dumps(records,indent=1)+'\n')

if __name__=='__main__':
    os.nice(9)
    sys.path.insert(0,str(M))
    if len(sys.argv)>1:run()
    else:
        from run152 import PY,env,B
        cfg=dict(env(T),CUDA_VISIBLE_DEVICES='',NVIDIA_VISIBLE_DEVICES='none',VK_DRIVER_FILES='/dev/null',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        subprocess.run([PY,'-Bu',__file__,'run'],cwd=B,env=cfg,check=True)
