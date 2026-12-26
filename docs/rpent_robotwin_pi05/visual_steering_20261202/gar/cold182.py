"""Compare full and forward-only cache builds with identical rows. No change to optimization steps."""
from pathlib import Path
import json,os,sys,time,statistics,hashlib,shutil
import numpy as np

def patch_fill(src):
    old='        r=super().run_training()'
    assert src.count(old)==1
    return src.replace(old,'''        if self.cfg.actor.get("fill159",False):
            from gar_prefix130 import prefix_update
            assert self.gradient_accumulation==1 and self.job117.name=='probe152'
            with self.worker_timer(), torch.no_grad(), prefix_update(self,self.cfg.actor.gar_prefix125):
                self.model.train()
                batch=next(self.data_iter)
                self._data_iter_offset+=1
                loss,_=self.get_train_model_output(batch)
                r={"loss":loss.detach().item(),"prefix_only":1.0}
        else:
            r=super().run_training()''')

def fingerprint(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else digest(f)
def digest(f):
    v=hashlib.sha256()
    while buf:=f.read(2**24):v.update(buf)
    return v.hexdigest()
def setup():
    from build182 import W,deck,write,read
    seed=deck(32,12,'smoke')
    root=W/'smoke'
    d=root/'active'/'matched-cold'
    d.mkdir(parents=True,exist_ok=True)
    base=np.load(root/'draws32.npy')
    lens=np.load(root/'lengths.npy',mmap_mode='r')
    idx=np.flatnonzero(lens>0)
    other=np.random.default_rng(182).choice(np.setdiff1d(idx,base),512-len(base),replace=False)
    order=np.r_[base,other].astype('i4')
    assert len(np.unique(order))==512 and len(order)==512
    slots=np.full(len(lens),-1,dtype='i4')
    slots[order]=np.arange(len(order))
    for name,array in [('slots',slots),('order',order)]:np.save(d/(name+'.npy'),array)
    write(d/'map.json',dict(batch=32,slots=512,active=512,lo=0,hi=16,gib=10.01,part=0,
        source='pixels',sha=fingerprint(d/'slots.npy'),version=182))
    for label in ('reference','forward'):
        target=deck(32,12,'cold-'+label)
        target.mkdir(exist_ok=True)
        for f in [*seed.glob('*.py'),seed/'mix143.json',seed/'label114.json',seed/'pool140d_labels.json']:
            if not f.exists():continue
            if label=='forward'and f.name=='train142_worker.py':
                text=patch_fill(f.read_text());compile(text,f.name,'exec')
                (target/f.name).write_text(text)
            else:shutil.copy2(f,target/f.name)
        write(target/'active159.json',dict(part=0,map=str(d/'slots.npy')))
    return d

def compare():
    from train182 import launch,mark,read,W,deck,maps174,write
    d=setup()
    rows=[]
    for label in ('reference','forward'):
        h=deck(32,12,'cold-'+label)
        receipt=W/f'cold-{label}.json'
        if receipt.is_file():
            r=read(receipt)
            assert r['order']==fingerprint(d/'order.npy') and r['worker']==fingerprint(h/'train142_worker.py')
        else:
            mark('cache_compare',trial=label,rows=512)
            start=time.time()
            with maps174.lease(d,True)as x:
                elapsed=launch(h,'fill')
                job=max(h.glob('trials/*/probe152'))
                stats=[read(job/f'train143-{k}.json')for k in [0,1]]
                assert all(s['step']==12 and not s['cache']['error']and not s['cache']['conflicts']for s in stats)
                with open(x['index'][0],'rb')as f:assert f.read()[::33].count(1)==512
                hashes={k:fingerprint(x[k][0])for k in ['index','ready','features','data']}
            v=[max(x,y)for x,y in zip(*(s['step_seconds'][3:12]for s in stats))]
            r=dict(mode=label,wall=elapsed,steady=statistics.median(v),timings=v,order=fingerprint(d/'order.npy'),
                   worker=fingerprint(h/'train142_worker.py'),hashes=hashes,
                   allocated=[s['allocated']for s in stats],reserved=[s['reserved']for s in stats])
            write(receipt,r)
        rows.append(r);print('CACHE',r,flush=True)
    base,fast=rows
    same=base['hashes']==fast['hashes']and base['order']==fast['order']
    gain=1-fast['steady']/base['steady']
    use=bool(same and gain>=.05 and max(fast['reserved'])<78)
    write(W/'cache-choice.json',dict(rows=rows,same=same,gain=gain,forward=use,slots=512,
          implementation=fingerprint(Path(__file__))))
    mark('cache_choice',same=same,gain=gain,forward=use)
if __name__=='__main__':
    if sys.argv[1]=='stage':print(setup())
    else:compare()
