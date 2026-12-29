"""Physics + official success + 200 settling ticks. Run each mode in a fresh worker."""
import sys,os,time,json,inspect
from pathlib import Path
import numpy as np
import fixed186,eeprobe186 as ee

def bench(task,step,n,root,label,vals):
    import torch
    start=time.monotonic()
    seconds=[]
    for i in range(3,n+3):
        at=time.monotonic()
        step(i)
        seconds.append(time.monotonic()-at)
        if task.eval_success:break
    torch.cuda.synchronize()
    took=time.monotonic()-start
    success=bool(task.eval_success)
    for _ in range(200):task.scene.step()
    stable=bool(task.check_success())
    q,w=map(np.array,zip(*vals))
    np.savez(root/(label+'.npz'),states=q,world=w,seconds=seconds)
    rec=dict(n=len(seconds)+3,elapsed=took,success=success,stable=stable,stats=dict(fixed186.stats))
    (root/(label+'.json')).write_text(json.dumps(rec))
    print(rec,flush=True)

if __name__=='__main__':
    template=inspect.getsource(ee.run).split('    cp=cProfile.Profile()')[0]
    template=template.replace('    for i in range(3):step(i)',"""    if 'fix' in label:fixed186.enable()
    for i in range(3):step(i)""")
    context=dict(vars(ee),bench=bench,fixed186=fixed186)
    exec(compile(template+'    bench(task,step,n,root,label,vals)\n','<eval-test>','exec'),context)
    context['run']()
    os._exit(0)
