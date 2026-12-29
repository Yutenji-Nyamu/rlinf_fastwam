"""Replay the original EE tape with live planning in physics, no model or renderer."""
import os, sys, time, gc, inspect, json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import eeprobe186 as ee
import pairedspeed186 as pair


def replay(task, step, count, root, label, vals, ref, world):
    import torch
    # Same solver and source as the paired timing, now actually execute the result.
    src=inspect.getsource(pair.compare)
    block=src[src.index('    from curobo.'):src.index('    rows=[]')]
    scope=dict(vars(pair),torch=torch)
    exec(compile("if True:\n"+block,"<mppi-reset>","exec"),scope)
    sync=scope['sync']
    if label=='combined':
        for obj in sync:
            obj.sync_cuda_time=False
    assert label in ('reference','reset','combined')
    start=time.monotonic()
    each=[]
    with patch.object(scope['ParallelMPPI'],'reset_seed',scope['orig'] if label=='reference' else scope['reset']):
        for i in range(3,count+3):
            at=time.monotonic()
            step(i)
            each.append(time.monotonic()-at)
            if task.eval_success:
                break
    torch.cuda.synchronize()
    elapsed=time.monotonic()-start
    success=bool(task.eval_success)
    for _ in range(200):
        task.scene.step()
    stable=bool(task.check_success())
    st,wo=map(np.array,zip(*vals))
    gap=np.abs(wo-world[:len(wo)]).max((1,2))*1000
    dq=np.abs(st-ref[:len(st)]).max(1)
    np.savez(root/(label+'.npz'),states=st,world=wo,seconds=each)
    rec=dict(label=label,steps=len(each)+3,clocked=len(each),elapsed=elapsed,
             seconds=elapsed/len(each),median=float(np.median(each)),success=success,stable=stable,
             max_state=float(dq.max()),max_object_mm=float(gap.max()),
             first_object_mm=next((i for i,val in enumerate(gap)if val>1.),None),
             peak_mib=torch.cuda.max_memory_reserved()/2**20)
    (root/(label+'.json')).write_text(json.dumps(rec))
    print(rec,flush=True)


if __name__=='__main__':
    src=inspect.getsource(ee.run).split('    cp=cProfile.Profile()')[0]
    src+='    replay(task,step,n,root,label,vals,ref,world)\n'
    ns=dict(vars(ee),replay=replay)
    exec(compile(src,"<physics-replay>","exec"),ns)
    ns['run']()
    os._exit(0)
