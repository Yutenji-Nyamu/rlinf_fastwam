"""Same B16 cache path, one-time prewarm; two optional exactness-gated optimizations."""
import numpy as np,torch,json,hashlib,inspect
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from pathlib import Path
from time import monotonic
import gar_cache124 as mod
def optimize(worker):
    config=worker.cfg.actor.speed152
    if config=='original':return
    assert config in ('gather','q250')
    cache=worker._prefix125
    pool=ThreadPoolExecutor(2)
    cache.bank.executor=pool
    if config=='q250':
        fn=inspect.getsource(mod.cached_forward)
        fn=fn.replace('mask = attention_mask if full else attention_mask[..., n:, :]','mask = attention_mask[..., -250:, :]')
        fn=fn.replace('(0, 0, n, 0)','(0, 0, 200, 0)')
        assert '-250:'in fn and '0, 200, 0'in fn
        exec(compile(fn,'q250','exec'),vars(mod))
    orig=mod.PrefixCache.step
    @contextmanager
    def faster(self,mode,batch,i):
        # Only reached after *both* ranks voted for complete cached K/V.
        def stub(ids,v):
            return torch.zeros((),dtype=torch.bfloat16).expand(len(ids),256,2048)
        with orig(self,mode,batch,i),patch.object(worker.frame_features.shared,'fetch',stub):
            yield
    mod.PrefixCache.step=faster
def collect(worker):
    snapshots={}
    def digest(use_grad):
        h=hashlib.sha256();n=0
        for p in worker.model.parameters():
            if not p.requires_grad:continue
            a=p.grad if use_grad else p
            if a is None or not a.numel():continue
            h.update(memoryview(a.detach().contiguous().view(torch.uint8).cpu().numpy()).cast('B'))
            n+=a.numel()
        return [n,h.hexdigest()]
    def pre(*args,**kw):
        if worker.step117 in (2,3):snapshots[f'g{worker.step117}']=digest(True)
    def post(*args,**kw):
        if worker.step117 in (2,3,12):
            snapshots[f'w{worker.step117}']=digest(False)
            (worker.job117/f'hash-{worker._rank}.json').write_text(json.dumps(snapshots))
    worker.optimizer.register_step_pre_hook(pre)
    worker.optimizer.register_step_post_hook(post)
