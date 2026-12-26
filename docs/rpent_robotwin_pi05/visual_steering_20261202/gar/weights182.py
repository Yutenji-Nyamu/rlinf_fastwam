"""Offline experiment on the next 526 episodes. No model, optimizer or GPU."""
import os,sys,subprocess,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
M=HERE.parent
T=M.parent/'train174-32-12'
POOL=M/'round181order'

def run():
    from guide182 import kernels,weighted,extrapolate,COLUMNS,choose
    import train142, numpy as np
    from omegaconf import OmegaConf
    sys.path.insert(0,str(POOL))
    import guide174 as g
    import style_data152 as ds
    from run152 import JOBS
    assert Path(g.__file__).parent==POOL
    cfg=ds.configure(OmegaConf.load(sorted((JOBS/'gar174-one/launches').glob('*/size_ranking.yaml'))[0]),POOL/'pool526')
    d=ds.metadata(cfg)
    # Reuse exactly the previous 96,000 real trajectory start indices for a paired comparison.
    ids=np.array([d.index(int(i)*32+j) for i in np.linspace(0,99999,3000,dtype=int) for j in range(32)])
    g.H=160
    c,n=g.catalog(d.rows,d.info,ds.prev.EVENTS)
    idx=ds.NEW;stats={}
    for r in d.info:
        starts=np.array(r['starts']);m=len(starts)
        if r['style']=='follow':
            dest=extrapolate(starts,r['stop'],r['goals'],r['guide'])
            for j,(t,when)in enumerate(zip(starts,dest)):
                if when<=t:continue
                ix=idx+j;a=when-t-1;col=COLUMNS.index(r['col'])
                if when in r['goals']:
                    stat=stats.setdefault('near'if a<50 else 'far',[0,0,0])
                    stat[0]+=1;stat[1]+=int(c[ix,a,col]==2)
                c[ix][c[ix]==2]=0
                c[ix,a,col]=2
                if when in r['goals']:stat[2]+=int(c[ix,a,col]==2)
        idx+=m*(1 if r['style']in ('recovery','follow')else 2)
    assert idx==len(c)
    rng=np.random.default_rng(181);hist=np.zeros(21,int);mass={};actual=0
    # The expanded 14D mask is only needed for end-to-end derivative checks.
    for x in np.array_split(ids,150):
        valid=np.arange(160)<n[x,None]
        b=choose(rng,c[x],valid)
        assert b[c[x]==2].all()and not b[~valid].any()
        actual+=int(valid.sum());hist+=np.bincount(b.sum((1,2)),minlength=21)
        for key,k in kernels().items():
            extra=b.astype('f')*k[0]
            for l,z in enumerate(k[1:],1):
                extra[:,l:]=np.maximum(extra[:,l:],z*b[:,:-l])
                extra[:,:-l]=np.maximum(extra[:,:-l],z*b[:,l:])
            before=14*valid.sum(1)
            plus=((extra*valid[:,:,None]).sum(1)*[6,6,1,1]).sum(1)
            mass[key]=mass.get(key,0.)+float((plus/(before+plus)).sum())
    import torch
    flags=torch.from_numpy(b[:6,:,[0]*6+[2]+[1]*6+[3]])
    valid=torch.from_numpy(valid[:6])
    a=torch.ones((6,160,32),requires_grad=True)
    loss=weighted(a,valid,flags);loss.backward()
    assert loss.item()==1 and a.grad[:,:,14:].abs().sum()==0 and not a.grad[~valid].any()
    y=torch.zeros(1,15,14,dtype=torch.bool);y[:,5,0:6]=True;y[:,8,0:6]=True
    OK=torch.ones(1,15,dtype=torch.bool);OK[:,-2:]=False
    a=torch.ones((1,15,32),requires_grad=True);weighted(a,OK,y).backward()
    grad=a.grad[0,:,0]/a.grad[0,0,0]
    assert torch.allclose(grad,torch.tensor([1,1,1,1.25,1.75,2,1.75,1.75,2,1.75,1.25,1,1,0,0]))
    r=dict(data='526 matched starts, prior draw order',windows=len(ids),eligible=stats,actual_steps=actual,counts=hist.tolist(),
        points_per100=100*int(hist@np.arange(21))/actual,neighborhood=kernels(),
        added_fraction={k:v/len(ids) for k,v in mass.items()},relative_grad=grad.tolist())
    print(json.dumps(r));(HERE/'weights182.json').write_text(json.dumps(r,indent=1))
if __name__=='__main__':
    sys.path.insert(0,str(M))
    if len(sys.argv)>1:run()
    else:
        from run152 import PY,env,B
        cfg=dict(env(T),CUDA_VISIBLE_DEVICES='',NVIDIA_VISIBLE_DEVICES='none',VK_DRIVER_FILES='/dev/null',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        subprocess.run([PY,'-Bu',__file__,'run'],cwd=B,env=cfg,check=True)
