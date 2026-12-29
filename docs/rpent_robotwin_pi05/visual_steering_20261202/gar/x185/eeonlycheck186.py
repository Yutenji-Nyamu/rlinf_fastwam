"""RT2 physics run with a real X tape. Use fresh workers and official settling.
No rendering, policy calls, teacher, or action substitutions.
"""
import os,sys,time,inspect,json,hashlib
import numpy as np
import eeprobe186 as ee,eeonly186 as opt
def test(task,step,vals,ref,world,n,root,label):
    import torch
    if label.startswith('active'):opt.bind(task)
    torch.cuda.synchronize()
    t=time.monotonic()
    seconds=[]
    for i in range(3,n+3):
        tic=time.monotonic()
        step(i)
        torch.cuda.synchronize()
        seconds.append(time.monotonic()-tic)
        if task.eval_success:break
    total=time.monotonic()-t
    official=bool(task.eval_success)
    for _ in range(200): task.scene.step()
    stable=bool(task.check_success())
    q,w=map(np.array,zip(*vals))
    np.savez(root/(label+'.npz'),states=q,world=w,seconds=seconds)
    def first(a,b):
        return next((j for j,(x,y) in enumerate(zip(a,b)) if not np.array_equal(x,y)),None)
    rec=dict(steps=len(seconds)+3,official=official,stable=stable,measured=len(seconds),
        elapsed=total,median=float(np.median(seconds)),peak_MiB=torch.cuda.max_memory_reserved()/2**20,
        first_state_diff=first(q,ref),first_object_diff=first(w,world),
        active=dict(opt.active186.stats),stats=dict(opt.stats),
        sha=hashlib.sha256(q.tobytes()+w.tobytes()).hexdigest())
    (root/(label+'.json')).write_text(json.dumps(rec))
    print(rec,flush=True)

if __name__=='__main__':
    block=inspect.getsource(ee.run).split('    cp=cProfile.Profile()')[0]
    ctx=dict(vars(ee),test=test)
    exec(compile(block+'    test(task,step,vals,ref,world,n,root,label)\n','<ee-physics>','exec'),ctx)
    ctx['run']()
    os._exit(0)
