"""Compare changes of the same four sequences over four intervals at every precision."""
from pathlib import Path
import sys,os,subprocess,time,json

if __name__=='__main__' and len(sys.argv)==1:
    assert os.environ['CUDA_VISIBLE_DEVICES']=='5,6'
    py=Path.home()/'venvs/fastwam-7faa-py310-cu128/bin/python'
    jobs=[subprocess.Popen([py,'-Bu',__file__,str(card)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(card))) for card in (5,6)]
    assert [p.wait() for p in jobs]==[0,0]
    sys.exit(0)

def run(card):
    import torch
    import numpy as np
    from torch.nn import functional as F
    from teacher_batch import samples,teacher,D
    assert os.environ['CUDA_VISIBLE_DEVICES']==card and torch.cuda.device_count()==1
    torch.set_num_threads(3)
    net=teacher().cuda()
    batch,tgt=samples()
    assert len(tgt)==20
    batch=tuple(x.pin_memory() for x in batch)
    rows=[]
    def changes(x):
        return x.reshape(4,5,-1).diff(dim=1)
    def once(dtype):
        x,e,k=(x.cuda(non_blocking=True) for x in batch)
        empty=x.new_zeros((20,3,224,224))
        with torch.inference_mode(),torch.autocast('cuda',dtype=dtype,enabled=dtype!=torch.float32):
            layers,start=net.inference(x,e,k,empty,empty,[],[0,1,2])
            out=layers[-1][:,:,start:,:].float().reshape(60,16,16,2048)
            return F.avg_pool2d(out.permute(0,3,1,2),4).flatten(2).transpose(1,2).reshape(20,3,16,2048).cpu()
    for label in (['fp32','tf32'] if card=='5' else ['bf16','fp16']):
        torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=(label=='tf32')
        dtype={'bf16':torch.bfloat16,'fp16':torch.float16}.get(label,torch.float32)
        out=once(dtype)
        seconds=[]
        for _ in range(3):
            t=time.perf_counter()
            out=once(dtype)
            seconds.append(time.perf_counter()-t)
        for storage in [torch.bfloat16,torch.float16]:
            y=out.to(storage).float()
            row=dict(method=label,storage=str(storage),rate=20/float(np.median(seconds)),finite=bool(torch.isfinite(y).all()))
            if row['finite']:
                a,b=changes(tgt),changes(y)
                row.update(error=float((y-tgt).norm()/tgt.norm()),change=float((b-a).norm()/a.norm()),
                           cos=float(F.cosine_similarity(a,b,dim=-1).mean()))
            rows.append(row)
            print(row,flush=True)
        (D/f'precision-{card}.json').write_text(json.dumps(rows,allow_nan=False,indent=2))

if __name__=='__main__':run(sys.argv[1])
