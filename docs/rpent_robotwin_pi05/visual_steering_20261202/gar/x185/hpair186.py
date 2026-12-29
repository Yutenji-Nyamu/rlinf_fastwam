"""Same q and target. Compare the original solve, the buffered solve and another
original solve before advancing the actual RT2 scene with the original result.
"""
import time,sys,json,os,inspect
from unittest.mock import patch
import numpy as np
import eeprobe186 as ee
import hcache186

def run_pair(step,n,task,root,label):
    from curobo.util.sample_lib import HaltonGenerator as HG
    import torch
    old=(HG.__init__,HG.reset)
    hcache186.enable()
    fast=(HG.__init__,HG.reset)
    rows=[]
    def wrap(fn,side):
        def solve(*args,**kw):
            def run(use):
                choice=fast if use else old
                with patch.object(HG,'__init__',choice[0]),patch.object(HG,'reset',choice[1]):
                    torch.cuda.synchronize()
                    tick=time.monotonic()
                    y=fn(*(v.copy() if isinstance(v,np.ndarray) else v for v in args),**kw)
                    torch.cuda.synchronize()
                    return {k:v.copy() if isinstance(v,np.ndarray) else v for k,v in y.items()},time.monotonic()-tick
            def match(a,b):
                return a.keys()==b.keys() and all(np.array_equal(a[k],b[k])for k in a)
            if len(rows)//2%2:
                b,tb=run(True);a,ta=run(False)
            else:
                a,ta=run(False);b,tb=run(True)
            record=dict(arm=side,base=ta,fast=tb,same=match(a,b))
            if not record['same']:
                c,tc=run(False)
                record.update(original_repeat=match(a,c),fast_repeat=match(b,c))
            rows.append(record)
            with (root/(label+'.jsonl')).open('a')as f:print(json.dumps(record),file=f)
            return a
        return solve
    for side in ('left','right'):
        key=side+'_plan_path'
        setattr(task.robot,key,wrap(getattr(task.robot,key),side))
    for i in range(3,n+3):
        step(i)
        if task.eval_success:break
    result=dict(rows=rows,stats=dict(hcache186.stats),task_done=bool(task.eval_success))
    (root/(label+'.json')).write_text(json.dumps(result))
    print(len(rows),result['stats'],flush=True)

if __name__=='__main__':
    block=inspect.getsource(ee.run).split('    cp=cProfile.Profile()')[0]
    ctx=dict(vars(ee),run_pair=run_pair)
    exec(compile(block+'    run_pair(step,n,task,root,label)\n','<compare-halton>','exec'),ctx)
    ctx['run']()
    os._exit(0)
