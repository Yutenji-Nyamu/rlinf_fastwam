"""Compare the real MPPI tensors in every reset of a live episode.
Repeat using the same solver and its own sample count, dtype, and device.
"""
import inspect,json,os,time
from unittest.mock import patch
from statistics import median
import numpy as np
import active186,eeprobe186 as ee

def verify(task,step,n,root,label):
    import torch
    from curobo.opt.particle import parallel_mppi as m
    from curobo.util.sample_lib import SampleLib
    active186.enable()
    fast=m.SampleLib
    reset=m.ParallelMPPI.reset_seed
    trials=[]
    def pair(self):
        def run(factory):
            with patch.object(m,'SampleLib',factory):
                torch.cuda.synchronize()
                at=time.perf_counter()
                reset(self)
                torch.cuda.synchronize()
                dt=time.perf_counter()-at
                mean=self.mean_lib.halton_generator
                tensors=[self._sample_set.clone(),self._sample_iter.clone(),
                         self.sample_lib.samples.clone(),mean._sample_buffer.clone(),
                         mean._int_gen.get_state(),torch.cuda.get_rng_state(),torch.get_rng_state()]
                return dt,tensors
        if len(trials)//2%2:
            db,b=run(fast);da,a=run(SampleLib)
        else:
            da,a=run(SampleLib);db,b=run(fast)
        ok=[torch.equal(x,y) for x,y in zip(a,b)]
        trials.append(dict(base=da,test=db,exact=all(ok),fields=ok,
                        shape=list(a[0].shape),ratio=self.sample_params.sample_ratio))
        assert all(ok),trials[-1]
    with patch.object(m.ParallelMPPI,'reset_seed',pair):
        for i in range(3,n+3):
            step(i)
            if task.eval_success:break
    result=dict(trials=trials,stats=dict(active186.stats),
        base=median(x['base'] for x in trials),test=median(x['test'] for x in trials))
    (root/(label+'.json')).write_text(json.dumps(result))
    print(len(trials),result['stats'],result['base'],result['test'],flush=True)
if __name__=='__main__':
    block=inspect.getsource(ee.run).split('    cp=cProfile.Profile()')[0]
    ctx=dict(vars(ee),verify=verify)
    exec(compile(block+'    verify(task,step,n,root,label)\n','<compare-active>','exec'),ctx)
    ctx['run']()
    os._exit(0)
