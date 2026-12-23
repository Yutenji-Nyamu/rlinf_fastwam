"""CPU exercises of the production cache and trainer. No substitute images or optimizer changes."""
import sys,os
from pathlib import Path
from switch155 import G,M,B,read,write
from build159 import directory,W
import numpy as np
def main(kind,w,l):
    h=directory(w,l)
    sys.path.insert(0,str(h))
    import train142 as tr,style_data152 as ds
    j,c=tr.prepare('check')
    assert j.name=='gar159-one'and c.actor.global_batch_size==w and c.actor.micro_batch_size==w//2
    assert len(c.actor.size_retained_layers)==l and list(c.actor.gar_keep)==[100000,90000]
    assert c.actor.speed152=='original' and c.actor.gar_parent==read(G/'finished.json')['raw']
    assert c.runner.save_interval==500 and c.actor.gar_shared130 and c.actor.size_shared_vision
    data=ds.metadata(c)
    assert data.width==w and len(data)==c.runner.max_steps*w
    if kind=='focus':write(W/'focus.json',data.focus.tolist());return
    import train142_worker,mem159,style_cache152 as sc,torch,gar_shared130 as sh
    torch.set_num_threads(1)
    frames=0
    for p,start in enumerate(ds.edges(w)[:-1]):
        if kind=='images' and p>0:break
        slots=np.load(Path(c.actor.map159).parent.parent/f'{w}-{p}/slots.npy')
        for step in (start,ds.edges(w)[p+1]-1):
            ids=np.array([data.index(i)for i in range(step*w,step*w+80*w)])
            if step!=start:ids=ids[:w]
            assert np.all(slots[ids[ids>=ds.NEW] if w==32 else ids]>=0)
            frames+=len(ids)
    _,fc=tr.prepare('fill')
    fill=ds.metadata(fc)
    order=np.load(Path(c.actor.map159).parent/'order.npy')
    assert len(fill)>=len(order) and len(fill)-len(order)<w
    assert all(fill.index(i)==order[i%len(order)]for i in range(len(fill)))
    cfg=mem159.state(c)
    b=w//2
    if kind=='images':
        c.data.num_workers=0
        rows=[]
        for rank in [0,1]:
            feed,_=ds.loader(c,2,rank)
            it=iter(feed)
            for step in range(3):
                obs,y,n,k=next(it)
                expect=[data.index(i)for i in range(step*w+rank,(step+1)*w,2)]
                assert len(y)==b and np.array_equal(k,expect) and np.isfinite(y).all()and min(n)>0
                rows+=expect
            del it
        write(h/'read159.json',dict(n=len(rows),sources=np.bincount(ds.channel_index(data)[rows],minlength=11).tolist()))
        return
    sc._slots=np.load(c.actor.map159)
    sc._all=w==64
    vis=mem159.Images(cfg)
    bank=mem159.Bank(cfg)
    prefix=sc.Prefix(None,None,None,None,bank)
    image=sc.Frames(None,None,None,None,vis)if w==64 else None
    for i in range(3):
        vis.publish(list(range(b)),i,torch.full((b,*mem159.FEATURE_SHAPE),i+1,dtype=torch.bfloat16))
    vis2=mem159.Images(cfg)
    assert vis2.initial_frames==b and vis2.fetch([0,b-1],2).eq(3).all()
    bank.update([((i,b'input'),torch.full(sh.SHAPE,i+1,dtype=torch.bfloat16)) for i in range(b)])
    restored=mem159.Bank(cfg)
    prefix=sc.Prefix(None,None,None,None,restored)
    keys=[(int(i),b'input')for i in order[:b][::-1]]
    stage=torch.empty((b,*sh.SHAPE),dtype=torch.bfloat16)
    assert prefix.prepare(keys,stage)==(True,{}) and all(t.eq(b-i).all()for i,t in enumerate(stage))
    assert not prefix.prepare([(k,b'other')for k,_ in keys],stage)[0] and restored.conflicts==b
    write(h/'tested159.json',dict(batch=w,micro=b,retained=l,steps=100000,starts=116079,
         sample_checks=frames,warmup_unique=len(order),readback_rows=b,rejected_wrong_text=b,share_rows=vis2.initial_frames,
         segments=ds.edges(w),interval=c.runner.save_interval,optim_steps=c.actor.optim.total_training_steps,cache=True))
    print('passed',w,l,flush=True)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
