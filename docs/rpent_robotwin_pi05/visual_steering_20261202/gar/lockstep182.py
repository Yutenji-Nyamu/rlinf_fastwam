"""Private-to-probe RNG control and same-query attention checks. Never imported in the training worker."""
from pathlib import Path
import shutil

def install(h,name,before,after):
    path=h/name
    s=path.read_text()
    assert s.count(before)==1,(name,before[:78])
    out=s.replace(before,after)
    compile(out,name,'exec')
    path.write_text(out)

def sandbox():
    from train182 import deck
    base=deck(32,12,'cold-reference')
    h=deck(32,12,'same-input')
    h.mkdir(exist_ok=True)
    for src in base.iterdir():
        if src.is_file() and src.suffix in {'.py','.json'}:shutil.copy2(src,h/src.name)
    install(h,'train142_worker.py','        obs,actions,lengths,keys=batch','''        obs,actions,lengths,keys=batch
        assert self.job117.name=='probe152' and self.cfg.runner.max_steps==12
        # A fresh actor can arrive at its first model call with a different random state.
        import random
        global trace182
        trace182=(self.job117,self._rank,len(self.stats142['loss']))
        seed=20261226+self._rank*1000+trace182[-1]
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)''')
    install(h,'train142_worker.py','    errors=bridge116._call(model,a,m,PI0Pytorch.forward,obs,a,','''    import hashlib
    folder,rank,step=trace182
    def sha(t):
        b=t.detach().contiguous().view(torch.uint8).cpu().numpy()
        return hashlib.sha256(memoryview(b).cast("B")).hexdigest()
    (folder/f"trace-{rank}-{step}.json").write_text(json.dumps([sha(z)for z in (a,n,m,y,obs.state)]))
    errors=bridge116._call(model,a,m,PI0Pytorch.forward,obs,a,''')
    install(h,'perf152.py','    def pre(*args,**kw):','''    snapshots["w0"]=digest(False)
    def pre(*args,**kw):''')
    # Compare every layer once per rank. Only prefix padding is perturbed, in this process,
    # on the current model, state, actual query, rotary position and mask.
    call='        out, _ = gemma.eager_attention_forward(ref, q, k, v, mask, ref.scaling)'
    install(h,'gar_cache124.py',call,call+'''
        global ab182
        if "ab182" not in globals():ab182=set()
        if idx not in ab182:
            from pathlib import Path
            with torch.no_grad():
                dead=mask[..., -1:, :n]!=0
                assert bool(dead.any()) and bool((~dead).any())
                assert bool(((mask[..., -length:, :n]!=0)==dead).all())
                kc=k.detach().clone()
                vc=v.detach().clone()
                for z in (kc,vc):z[:,:,:n].masked_fill_(dead.transpose(-1,-2),0.)
                y,_=gemma.eager_attention_forward(ref,q.detach(),kc,vc,mask,ref.scaling)
                assert torch.equal(out[:,-length:],y[:,-length:]),idx
                del y,kc,vc
            ab182.add(idx)
            if len(ab182)==18:
                rank=torch.distributed.get_rank()
                (Path(__file__).parent/f"paired-attention-{rank}").write_text(str(len(ab182)))''')
    return h

def resolve(h,d,lease):
    from maskcheck182 import train_test
    from train182 import read
    for rank in [0,1]:
        (h/f'paired-attention-{rank}').unlink(missing_ok=True)
    out=train_test(h,d,lease)
    trial=Path(read(h/'passed143.json')['job'])
    out['inputs']=[[read(trial/f'trace-{r}-{s}.json')for s in range(12)]for r in [0,1]]
    out['attention']=[int((h/f'paired-attention-{rank}').read_text())for rank in [0,1]]
    assert out['attention']==[18,18] and all(z['w0'][0] for z in out['hashes'])
    return out
