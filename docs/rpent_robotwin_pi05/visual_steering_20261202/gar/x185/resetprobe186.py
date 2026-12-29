"""Paired experiment only. Never install into the production service or change a shared library."""
import json, sys, time, os, inspect
from pathlib import Path
from unittest.mock import patch
import numpy as np
import eeprobe186 as ee

def compare(task, raw_step, n, root, label):
    import torch
    from curobo.opt.particle.parallel_mppi import ParallelMPPI as P
    orig=P.reset_seed
    pools={}
    rows=[]
    def cached(self):
        key=(id(self),self.n_problems,self.action_horizon,self.d_action,self.n_iters,
             self.seed,self.sampled_particles_per_problem,self.sample_per_problem,
             self.sample_params.fixed_samples)
        if key not in pools:
            orig(self)
            pools[key]=self._sample_set.clone()
            return
        self._sample_set.copy_(pools[key])
        self._sample_iter.zero_()
        self._sample_iter_n=0
        super(P,self).reset_seed()
    def wrap(fn,side):
        def pair(*args,**kwargs):
            base=None
            tm={}
            def attempt(mode):
                t=time.monotonic()
                with patch.object(P,'reset_seed',cached if mode=='cache' else orig):
                    y=fn(*args,**kwargs)
                torch.cuda.synchronize()
                tm[mode]=time.monotonic()-t
                return {k:np.asarray(v).copy() for k,v in y.items()}
            for mode in (('original','cache') if len(rows)//2%2==0 else ('cache','original')):
                if mode=='original':base=attempt(mode)
                else:modified=attempt(mode)
            def match(b):
                return all(k in b and np.array_equal(v,b[k]) for k,v in base.items()) and base.keys()==b.keys()
            same=match(modified)
            rec=dict(side=side,eq=same,clones=len(pools),**tm)
            if not same:rec['repeat_eq']=match(attempt('repeat'))
            rows.append(rec)
            with (root/(label+'-compare.jsonl')).open('a') as f:print(json.dumps(rec),file=f)
            return {k:v.item() if v.ndim==0 else v for k,v in base.items()}
        return pair
    for side in ('left','right'):
        key=side+'_plan_path'
        setattr(task.robot,key,wrap(getattr(task.robot,key),side))
    for i in range(3,n+3):
        raw_step(i)
        if task.eval_success:break
    passed=bool(task.eval_success)
    settled=False
    if passed:
        for _ in range(200):task.scene.step()
        settled=bool(task.check_success())
    warm=rows[4:]
    summary=dict(official=passed,settled=settled,steps=i+1,calls=len(rows),exact=sum(r['eq'] for r in rows),pools=len(pools),
        after_warmup=len(warm),original=sum(r['original'] for r in warm),cache=sum(r['cache'] for r in warm),
        repeated=sum(r.get('repeat_eq',False)for r in rows))
    (root/(label+'-ab.json')).write_text(json.dumps(summary))
    print(summary,flush=True)

if __name__=='__main__':
    src=inspect.getsource(ee.run)
    scope=dict(vars(ee),compare=compare)
    exec(compile(src[:src.index('    cp=cProfile.Profile()')]+'    compare(task,step,n,root,label)\n','<reset-paired>', 'exec'),scope)
    scope['run']()
    os._exit(0)
