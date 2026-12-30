"""Single-worker cold start and whole-episode replay. Uses original physical commands."""
import inspect,os,json,sys,time,hashlib
from pathlib import Path
import numpy as np
bench=Path(__file__).resolve().parent
sys.path.insert(0,str(bench.parents[1]/'x186'))
sys.path.insert(0,str(bench.parent/'morning186'))
import eeprobe186 as old
def test(ep,trace,commands,ref,world,root,label,n,init,stats):
    import torch
    from robotwin.envs.robot import planner
    task=ep.task
    if 'fast' in label:
        import eeonly186
        eeonly186.bind(task)
    times=[]
    states=[trace(ep)]
    for i,u in enumerate(commands[:n]):
        start=time.monotonic()
        task.take_action(u.copy(),action_type='ee')
        states.append(trace(ep))
        torch.cuda.synchronize()
        times.append(time.monotonic()-start)
        if task.eval_success:break
    success=bool(task.eval_success)
    for _ in range(200):task.scene.step()
    stable=bool(task.check_success())
    q,w=map(np.array,zip(*states))
    out=dict(label=label,init=init,steps=len(times),first=times[0],median=float(np.median(times[1:])),total=sum(times),
        full=init+sum(times),official=success,stable=stable,peak_MiB=torch.cuda.max_memory_reserved()/2**20,
        warm=dict(stats),trajectory=hashlib.sha256(q.tobytes()+w.tobytes()).hexdigest())
    np.savez(root/(label+'.npz'),states=q,world=w,times=times)
    (root/(label+'.json')).write_text(json.dumps(out))
    print(out,flush=True)
if __name__=='__main__':
    s=inspect.getsource(old.run).split('    ep=make')[0]
    s+="""
    from robotwin.envs.robot import planner
    from defer186 import install
    stats=install(planner) if 'defer' in label or 'fast' in label else {}
    tic=time.monotonic()
    ep=make(t,seed,row['episode_info'])
    ep.task.actor_pose=True
    ep.task._update_render=lambda:None
    test(ep,trace,commands,ref,world,root,label,n,time.monotonic()-tic,stats)
"""
    ctx=dict(vars(old),test=test)
    exec(compile(s,'<test187>','exec'),ctx)
    ctx['run']()
    os._exit(0)
