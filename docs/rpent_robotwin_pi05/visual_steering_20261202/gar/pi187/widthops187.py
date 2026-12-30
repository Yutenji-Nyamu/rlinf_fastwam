"""Shape check on one true attention layer. Executed in the last probe update only."""
import time,json,torch
raw=[]
enabled=False
def take(fn,module,q,k,v,mask,out,scale):
    if raw or not enabled or not out.requires_grad or tuple(q.shape)[2]!=1128:return
    raw.extend((fn,module,q.detach(),k.detach(),v.detach(),mask.detach(),scale))
    def back(g):
        if len(raw)==7:raw.append(g.detach())
    out.register_hook(back)
def one(n):
    fn,module,q,k,v,mask,scale,g=raw
    with torch.enable_grad():
        u=q[:,:,-n:].contiguous().detach().requires_grad_(True)
        a=k.detach().requires_grad_(True);b=v.detach().requires_grad_(True)
        out,_=fn(module,u,a,b,mask[...,-n:,:],scale)
        tail=out[:,-160:]
        gu,ga,gb=torch.autograd.grad(tail,(u,a,b),grad_outputs=g[:,-160:])
        return [t.detach().contiguous() for t in (tail,gu[:,:,-160:],ga[:,:, -160:],gb[:,:, -160:])]
def check(job,rank):
    if len(raw)!=8:return
    ref=one(1128)
    table={}
    for n in (1128,160,232,360,616,872):
        sample=one(n)
        same=[torch.equal(u.view(torch.uint8),v.view(torch.uint8)) for u,v in zip(sample,ref)]
        delta=[float((u.float()-v.float()).abs().max())for u,v in zip(sample,ref)]
        torch.cuda.synchronize();t=time.perf_counter()
        for _ in range(5):one(n)
        torch.cuda.synchronize()
        table[n]=dict(equal=same,max_error=delta,ms=round((time.perf_counter()-t)*200,3))
    assert all(table[1128]['equal'])
    (job/f'query-{rank}.json').write_text(json.dumps(table))
    raw.clear()
