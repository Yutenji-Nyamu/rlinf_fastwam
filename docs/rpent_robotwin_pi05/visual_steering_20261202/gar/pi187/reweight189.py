"""Offline changes to joint guidance weights on the same observations. Read the current deck and held lease."""
import os,sys
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']==''
W=Path(__file__).resolve().parent
R=W.parent/'work187'
sys.path.insert(0,str(R))
src=(R/'grad187.py').read_text()
a=src.index('    main=guide182.weighted')
b=src.index('def calc(')
c=src.index('    names=',b)
body="""    err=(out-noise+a).square()
    losses=[guide182.weighted(err,real,known,scale=k)for k in [2.,3.,4.]]
    mark=known.float()
    exact=(err[...,:14]*mark).sum()/mark.sum().clamp_min(1)
    losses.append(exact)
    grads=[torch.autograd.grad(v,params,retain_graph=i<3) for i,v in enumerate(losses)]
    return [x.item()for x in losses],grads
"""
end="""    grads=[[torch.zeros_like(p) for p in params]for _ in range(4)]
    losses=[]
    for ix in range(64):
        loss,g=run(ix)
        for dst,vals in zip(grads,g):
            for v,d in zip(dst,vals):v.add_(d,alpha=1/64)
        losses.append(loss)
    stats=[]
    for k in range(3):
        ratio,cos=calc(grads[0],grads[k])
        _,align=calc(grads[3],grads[k])
        stats.append(dict(scale=k+2,norm_vs2=ratio,cos_vs2=cos,alignment=align,loss=float(np.mean(losses,axis=0)[k])))
    print('COMPARE',json.dumps(dict(draw=update,cells=int(chosen.sum()),stats=stats)),flush=True)
"""
exec(compile(src[:a]+body+src[b:c]+end,'read-only-guide','exec'))
