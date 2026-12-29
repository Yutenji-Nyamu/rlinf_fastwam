"""Measure the gradients reaching the shared 24 blocks, without a training update."""
from pathlib import Path
import os, sys
import train185 as t

def main():
    import torch
    import numpy as np
    from joint186 import Joint, reader, labels_cpu, loss_parts, relative, supervision, fk185, restore, weights
    from xdata import D, WEIGHTS, Windows, read, write
    from xmodel import load, features
    assert torch.cuda.device_count()==1
    torch.manual_seed(185)
    proc,base=load(WEIGHTS)
    base.vlm.cuda().eval()
    data=Windows()
    source=reader(0)
    vocab=proc.encode_language(read(D/'prompts.json'))['input_ids']
    batches=[]
    for i,rank in [(0,0),(0,1),(1,0),(1,1)]:
        ids,p,a,m,v=data.batch(i,rank)
        block=t.Block(ids,vocab,batch=32)
        out=[]
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            for j in range(len(block)):
                _,x,words=block[j]
                raw=(x.cuda().float()/255.-torch.tensor([.485,.456,.406],device='cuda'))/torch.tensor([.229,.224,.225],device='cuda')
                out.append(torch.cat(features(base,words.cuda(),raw.permute(0,1,4,2,3).contiguous()),1).bfloat16())
        batches.append((torch.cat(out).split(100,1),p,a,m,v,*labels_cpu(source,ids)))
    del base.vlm
    torch.cuda.empty_cache()
    net=Joint(base,200).cuda().train()
    if len(sys.argv)>2:
        restore(net,torch.load(sys.argv[2],map_location='cpu',weights_only=True,mmap=True))
    params=list(net.tr.blocks.parameters())
    wr,ws=weights(999)
    report=[]
    for i,(ctx,*batch) in enumerate(batches):
        torch.cuda.manual_seed(18500000+i)
        p,a,m,v,start,spans,f,vis=[torch.from_numpy(x).cuda() for x in batch]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred,grids=net(ctx,p,torch.randn_like(a),a,m,v)
        parts=loss_parts(pred,a,m,v)
        rel=wr*relative(pred,a,v,start,spans).mean()
        space=ws*supervision.spatial(grids,f,vis,delta=True).mean()
        row=dict(parts=parts.tolist()+[rel.item(),space.item()],coop=int(fk185.cooperation_mask(start,spans,v).any(1).sum()))
        def grad(loss):
            return torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
        def dot(g,h):
            return sum((x.float()*y.float()).sum() for x,y in zip(g,h) if x is not None and y is not None).item()
        orig=grad(parts.sum())
        n=dot(orig,orig)**.5
        row['action']=n
        for name,value in [('relative',rel),('space',space)]:
            g=grad(value)
            size=dot(g,g)**.5
            row[name]=dict(norm=size,ratio=size/n,cos=dot(g,orig)/max(n*size,1e-30))
            del g
        report.append(row)
        print('shared block gradient',row,flush=True)
        del pred,grids,orig,parts,rel,space,value
    write(D/'calibration186.json',dict(windows=512,blocks=24,weights=[wr,ws],source=Path(sys.argv[2]).name,rows=report))


if __name__=='__main__':
    if len(sys.argv)==2:
        os.execve(t.PY,[str(t.PY),'-Bu',str(Path(__file__).resolve()),'inner',sys.argv[1]],t.runtime())
    assert os.environ['CUDA_VISIBLE_DEVICES']=='5' and len(sys.argv)==3
    main()
