"""For the paired 512-row cache pilot only. Test masked attention using matched full rows in RAM."""
from pathlib import Path
import json,os,time,sys,numpy as np
A=Path(__file__).resolve().parent
H=A.parents[1]/'handoff182'
L=H/'smoke/active/matched-cold/lease.json'
def read(f):return json.loads(f.read_bytes())
def capture(lease):
    assert lease['batch']==32 and lease['slots']==512
    p,dev,ino,n=lease['data']
    assert Path(p).parent==Path('/proc')/str(lease['pid'])/'fd'
    f=open(p,'rb',buffering=0)
    s=os.fstat(f.fileno())
    assert (s.st_dev,s.st_ino,s.st_size)==(dev,ino,n) and n==512*17842176
    return f
def run():
    first=read(L)
    if (H/'cold-difference.json').exists()or (H/'guarded182.json').exists():return
    with capture(first)as x:
        for _ in range(480):
            if (H/'guarded182.json').exists()or not Path(first['data'][0]).exists():return
            new=read(L)
            if new['pid']!=first['pid']:return
            if new['data'][2]!=first['data'][2]:break
            time.sleep(1)
        else:return
        with capture(new)as y:
            for _ in range(560):
                if (H/'cold-difference.json').is_file():break
                if not Path(new['data'][0]).exists():return
                time.sleep(1)
            else:return
            d=read(H/'cold-difference.json')['difference']
            if d['accessible'] or not d['masked']:return
            import torch
            torch.set_num_threads(3)
            gen=torch.Generator().manual_seed(182)
            valid=np.load(A.parents[1]/'train182-cold-record-32-12/visible.npy')
            files=[np.memmap(q,'<u2','r',shape=(512,18,2,968,256))for q in (x,y)]
            candidates=np.array(d['per_slot']).reshape(16,32)
            indices=[int(32*i+s.argmax())for i,s in enumerate(candidates)if s.max()]
            peaks=[];rows=[]
            for i in indices:
                a,b=[torch.from_numpy(np.array(f[i])).view(torch.bfloat16).float()for f in files]
                assert torch.isfinite(a).all() and torch.isfinite(b).all()
                mask=torch.tensor(valid[i],dtype=torch.bool)
                assert torch.equal(a[:,:,mask],b[:,:,mask]) and not torch.equal(a,b)
                suffix=torch.randn((18,2,160,256),generator=gen,dtype=torch.bfloat16).float()
                query=torch.randn((18,160,256),generator=gen,dtype=torch.bfloat16).float().requires_grad_()
                allowed=torch.cat((mask,torch.ones(160,dtype=torch.bool)))
                def check(kv):
                    k,v=torch.cat((kv,suffix),2).unbind(1)
                    scores=query@k.transpose(1,2)/16
                    p=torch.softmax(scores.masked_fill(~allowed,torch.finfo(torch.float32).min),-1)
                    assert torch.count_nonzero(p[:,:,~allowed])==0
                    z=p@v
                    grad,=torch.autograd.grad(z.square().sum(),query)
                    return z.detach(),grad
                qa,da=check(a);qb,db=check(b)
                assert torch.equal(qa,qb)and torch.equal(da,db)
                peaks.append(float((qa-qb).abs().max()));rows.append(i)
            assert rows
            info=dict(keys='real',queries='seeded test',slots=rows,token_rows=len(rows)*18*160,
                      output_max=max(peaks),gradient_max=0,masked_weight_max=0)
            (H/'cold-witness.json').write_text(json.dumps(info));print(info)
if __name__=='__main__':run()
