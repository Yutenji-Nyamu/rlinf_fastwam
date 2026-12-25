"""Audit production draws, cells and masked-loss gradients at all three cache boundaries."""
from build174 import W,T,write,read
import numpy as np,sys,torch
sys.path.insert(0,str(T))
import train142 as tr,style_data152 as ds,guide174 as guide
def check():
    _,cfg=tr.prepare('check')
    data=ds.metadata(cfg)
    cells,n=data.catalog
    channels=ds.channel_index(data)
    assert len(cells)==len(channels)
    mask=cells.max(2)==2
    assert not (mask & (np.arange(100)>=n[:,None])).any()
    allkeys=np.concatenate([np.arange(a+edge,a+edge+size) for rows in data.route for a,_,edge,size in rows])
    assert len(allkeys)==16503 and mask[allkeys].sum()==16503
    report=[]
    torch.set_num_threads(1)
    for part,t in enumerate(ds.edges(32)[:-1]):
        slots=np.load(W/f'active/32-{part}/slots.npy')
        assert min(slots[allkeys])>=0
        ids=np.array([data.index(i) for i in range(t*32,t*32+32000)])
        assert min(slots[ids])>=0
        known=np.concatenate([guide.targets(data.catalog,ids[i:i+512],cfg.actor.seed,part,i) for i in range(0,len(ids),512)])
        times=np.arange(100)[None,:]
        assert not known[times>=n[ids,None]].any()
        assert np.all(known[:,:,[0,7,6,13]][cells[ids]==2])
        k=known[:,:,[0,7,6,13]].sum((1,2))
        assert k.max()==8
        c=channels[ids]
        report.append(dict(step=t,starts=len(ids),visible=len(allkeys),groups=np.bincount(c,minlength=11).tolist(),points=np.bincount(k).tolist(),
            n_valid=float(n[ids].mean()),avg=float(k.mean()),anchor=int(mask[ids].sum()),far=int(mask[ids,50:].sum()),
            style_and_mask=[[int(np.sum((c==j)&(k==0))),int(np.sum((c==j)&(k>0)))] for j in range(11)]))
    errs=torch.ones((2,100,32),requires_grad=True)
    valid=torch.arange(100)[None,:]<torch.tensor([[17],[100]])
    b=torch.zeros_like(errs[...,:14],dtype=torch.bool);b[:,1,:6]=1
    loss=guide.weighted(errs,valid,b)
    loss.backward()
    assert loss==1 and not errs.grad[0,17:].any() and not errs.grad[:,:,14:].any()
    assert errs.grad[0,1,0]==4*errs.grad[0,0,0]
    result=dict(parts=report,vectors=len(cells),fork_starts=len(allkeys),lost=0,padding=0,ratio=4)
    write(W/'sampling174.json',result)
    print('OK174',result)
if __name__=='__main__':check()
