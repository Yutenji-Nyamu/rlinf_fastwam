"""Read-only CPU diagnostic at initialization, 1000 and 2500 steps.
No device contexts, optimization, checkpoint retention, or writes to the run.
"""
import gc
import json
import os
from pathlib import Path
from statistics import median
import sys
import time

import train185 as trainer

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]/'handoff182/x186'
REPORT = BASE/'recheck186'


def inputs(torch, net, proc):
    from xdata import Windows, D, read
    from xmodel import features
    from joint186 import reader, labels_cpu
    data = Windows()
    source = reader(0)
    vocab = proc.encode_language(read(D/'prompts.json'))['input_ids']
    rows = []
    with torch.no_grad():
        for index in range(4):
            ids, p, a, m, v = (x[:8] for x in data.batch(index//2, index % 2))
            _, pixels, words = trainer.Block(ids, vocab, batch=8)[0]
            raw = (pixels.float()/255-torch.tensor([.485,.456,.406]))/torch.tensor([.229,.224,.225])
            ctx = features(net, words, raw.permute(0,1,4,2,3).contiguous())
            rows.append((ids.tolist(), tuple(x.float().clone() for x in ctx),
                         *(torch.from_numpy(x).clone() for x in (p,a,m,v,*labels_cpu(source,ids)))))
            print('inputs', index, flush=True)
    return rows


def report(torch, net, rows, step):
    from joint186 import relative, supervision, fk185, loss_parts, weights
    from xdata import write
    shared = list(net.tr.blocks.parameters())
    def grad(loss):
        return torch.autograd.grad(loss, shared, retain_graph=True, allow_unused=True)
    def dot(a, b):
        return sum((x*y).sum().item() for x,y in zip(a,b) if x is not None and y is not None)
    summary = []
    for i, (ids, ctx, p, a, m, v, start, spans, f, vis) in enumerate(rows):
        torch.manual_seed(18500000+i)
        pred, grids = net(ctx, p, torch.randn_like(a), a, m, v)
        main = loss_parts(pred,a,m,v)
        wr,ws=weights(999)
        rel = wr*relative(pred,a,v,start,spans).mean()
        space = ws*supervision.spatial(grids,f,vis,delta=True).mean()
        row = dict(ids=ids, parts=main.tolist()+[rel.item(),space.item()],
                   coop=int(fk185.cooperation_mask(start,spans,v).any(1).sum()))
        base = grad(main.sum())
        n = dot(base,base)**.5
        assert n > 0
        row['action'] = n
        for name, objective in [('relative',rel), ('space',space)]:
            g = grad(objective)
            norm = dot(g,g)**.5
            row[name] = dict(norm=norm,ratio=norm/n,cos=dot(g,base)/max(1e-30,norm*n))
            del g
        del base, pred, grids, rel, space, objective, main
        summary.append(row)
        print('data',step,i,row['coop'],row['space']['ratio'],flush=True)
    med = {name:{m:median(r[name][m] for r in summary) for m in ('ratio','cos')}
           for name in ('relative','space')}
    data = dict(step=step, device='cpu-fp32', blocks=24, groups=4, windows=32, full_weights=True,
                medians=med, rows=summary, epoch_s=time.time())
    json.dumps(data, allow_nan=False)
    write(REPORT/f'step-{step:06d}.json',data)
    print('complete',step,med,flush=True)


def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    os.nice(10)
    import torch
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    from xmodel import load
    from xdata import WEIGHTS, read, write
    from joint186 import Joint, restore
    torch.manual_seed(185)
    proc, base = load(WEIGHTS)
    rows = inputs(torch,base,proc)
    del base.vlm, proc
    model = Joint(base,200).eval()
    REPORT.mkdir(exist_ok=True)
    report(torch,model,rows,0)
    del model,base
    gc.collect()
    print('waiting for published checkpoint >=1000',flush=True)
    root = BASE/'run'
    for minimum in (1000,2500):
        while True:
            if not Path('/proc',str(owner)).exists():
                print('job exited before checkpoint')
                return
            path = root/'latest.json'
            if path.is_file():
                info=read(path)
                step=int(info['step'])
                assert info['version']==186
                if step >= minimum:
                    ckfile=root/f'step-{step:06d}.pt'
                    try:
                        assert ckfile.stat().st_size==info['step_bytes']
                        ck=torch.load(ckfile,map_location='cpu',weights_only=True,mmap=True)
                    except FileNotFoundError:
                        continue
                    assert ck['step']==step and ck['version']==186 and ck['window']==160
                    break
            time.sleep(5)
        _, base = load(WEIGHTS)
        del base.vlm
        model = Joint(base,200).eval()
        restore(model,ck)
        del ck
        report(torch,model,rows,step)
        del model,base
        gc.collect()
    write(REPORT/'done.json',dict(step=step,device='cpu',training_writes=0))


if __name__=='__main__':
    if len(sys.argv)==1:
        cfg=trainer.runtime()
        cfg.update(CUDA_VISIBLE_DEVICES='',NVIDIA_VISIBLE_DEVICES='none',
                   X186_SEM_RATE='0.5',X186_EXTERNAL_PIN='1',OMP_NUM_THREADS='6',MKL_NUM_THREADS='6')
        os.execve(trainer.PY,[str(trainer.PY),'-Bu',str(Path(__file__).resolve()),'inner'],cfg)
    owner=int(json.loads((BASE/'current.json').read_text())['worker'])
    assert b'restart186.py' in (Path('/proc')/str(owner)/'cmdline').read_bytes()
    assert len(sys.argv)==2 and sys.argv[1]=='inner'
    run()
