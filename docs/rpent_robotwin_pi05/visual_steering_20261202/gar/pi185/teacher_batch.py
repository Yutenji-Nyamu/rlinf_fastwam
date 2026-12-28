"""Real calibrated batches. Measure full precision and BF16 against the CPU reference."""
from pathlib import Path
import os,time,json,sys,subprocess
import numpy as np
import torch
from torch.nn import functional as F
from teacher import D,teacher,data

@torch.inference_mode()
def forward(model, batch, lower):
    x,e,k = batch
    # The camera poses are independent across B. Only the 3 views share attention.
    b=x.shape[0]
    empty=x.new_zeros((b,3,224,224))
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=lower):
        layers,start=model.inference(x,e,k,empty,empty,[],[0,1,2])
        out=layers[-1][:,:,start:,:].float().reshape(3*b,16,16,2048)
        desc=F.avg_pool2d(out.permute(0,3,1,2),4).flatten(2).transpose(1,2)
        return desc.reshape(b,3,16,2048).contiguous()

def samples():
    inputs=[r for r in data() if r[3] is not None]
    assert [r[0] for r in inputs]==[1,2,3,4]
    def stack(slot):
        return torch.from_numpy(np.concatenate([r[slot] for r in inputs])).float()
    images=stack(2).permute(0,1,4,2,3).contiguous().div_(255.)
    labels=torch.from_numpy(np.concatenate([np.load(D/f'feature-{r[0]}.npy')for r in inputs]))
    return (images,stack(4),stack(3)), labels

def worker(card):
    assert os.environ['CUDA_VISIBLE_DEVICES']==str(card) and torch.cuda.device_count()==1
    torch.set_num_threads(3)
    model=teacher().cuda()
    batch,target=samples()
    rows=[]
    lower=card==6
    for n in [1,4,8,16]:
        host=tuple(t[:n].pin_memory()for t in batch)
        def once():
            values=tuple(t.cuda(non_blocking=True)for t in host)
            return forward(model,values,lower).cpu()
        torch.cuda.reset_peak_memory_stats()
        out=once()
        delta=out-target[:n]
        assert torch.isfinite(out).all()
        times=[]
        for _ in range(5):
            start=time.perf_counter()
            out=once()
            times.append(time.perf_counter()-start)
        row=dict(b=n,mode='bf16' if lower else 'fp32',
                 triples_per_s=n/float(np.median(times)),peak_GiB=torch.cuda.max_memory_allocated()/2**30,
                 cosine=F.cosine_similarity(out,target[:n],dim=-1).mean().item(),
                 relative=float(delta.norm()/target[:n].norm()))
        rows.append(row)
        print(row,flush=True)
        (D/f'encoder-{card}.json').write_text(json.dumps(rows,indent=2))

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='check':
        x,y=samples()
        print([a.shape for a in x],y.shape)
    elif len(sys.argv)>1:worker(int(sys.argv[1]))
    else:
        assert os.environ['CUDA_VISIBLE_DEVICES']=='5,6'
        assert (D.parent/'x185/repeat-done.json').exists()
        jobs=[subprocess.Popen([sys.executable,'-Bu',__file__,str(card)],
             env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(card)))for card in (5,6)]
        assert [p.wait()for p in jobs]==[0,0]
