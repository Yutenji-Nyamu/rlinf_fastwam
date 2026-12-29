"""Record the native EE controller's paths and velocities. CPU replays consume these unchanged."""
import json, os, sys, time, traceback
from pathlib import Path
import fcntl
HERE=Path(__file__).resolve().parent
M=HERE.parent
H=M.parent/'handoff182'
OUT=H/'xremedy186'
sys.path[:0]=[str(M/'x186'),str(M/'five182'),str(M.parent.parents[2]/'ops')]
def read(p):return json.loads(p.read_bytes())
def setup():
    import eeprobe186 as ee
    import inspect
    scope=dict(vars(ee))
    src=inspect.getsource(ee.run)
    block=src[src.index('    script='):src.index('    from evalworker')]
    exec(compile('if True:\n'+block,'<headless>', 'exec'),scope)
def play(t,s,end):
    import numpy as np
    import hashlib
    from evalworker import trace,make,read,D,tasks
    from world182 import close,write
    os.environ['SIM_TWIN_TASK']=tasks[t]
    folder=H/'native186/scores'/str(t)/'5'/str(s)
    ref=read(folder/'result.json')
    row=read(D/'tasks'/tasks[t]/'bank.json')['by_seed'][str(s)]
    assert not ref['success'] and row['text']==ref['text'] and ref['space']=='ee'
    with np.load(folder/'tape.npz') as f:
        st,w,u=(f[k] for k in ('states','world','commands'))
    for k,x in [('states',st),('world',w),('commands',u)]:assert hashlib.sha256(x.tobytes()).hexdigest()==ref['hashes'][k]
    start=time.time()
    ep=make(t,s,row['episode_info'])
    task=ep.task
    task.actor_pose=True
    task._update_render=lambda:None
    assert task.get_info()==row['episode_info']
    ep.env.set_task_language(row['text'])
    tape=[trace(ep)]
    d=OUT/'native'/f'{t}-{s}'
    paths={}
    def bind(side):
        fn=getattr(task.robot,side+'_plan_path')
        def capture(target,*args,**kwargs):
            v=fn(target,*args,**kwargs)
            tag=side[0]+str(len(tape))
            for k,a in v.items():
                arr=np.asarray(a)
                if arr.dtype.kind in 'fbiuUS':
                    paths[tag+'_'+k]=arr.copy()
            paths[tag+'_request']=np.asarray(target).copy()
            return v
        setattr(task.robot,side+'_plan_path',capture)
    bind('left');bind('right')
    for a in u[:end]:
        task.take_action(np.array(a,dtype=float),action_type='ee')
        tape.append(trace(ep))
        if task.eval_success:break
    q,y=map(np.array,zip(*tape))
    n=len(tape)-1
    err=np.maximum(np.abs(q-st[:n+1]).max(1),np.abs(y-w[:n+1]).max((1,2)))
    first=lambda tol: int(np.flatnonzero(err>tol)[0]) if (err>tol).any() else n+1
    result=dict(t=t,seed=s,n=n,seconds=time.time()-start,success=bool(task.eval_success),
                first=first(0),first_bad=first(1e-5),maxerr=float(err.max()),fields=list(paths)[:12])
    d.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(d.with_suffix('.npz'),states=q,world=y,**paths)
    write(d.with_suffix('.json'),result)
    close(ep)
    print(result,flush=True)
def worker():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='5'
    m=read(Path(os.environ['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))
    assert m['physical_gpu']==5 and os.environ['LD_PRELOAD']==m['marker_path']
    setup()
    todo=read(OUT/'todo.json')
    while not (OUT/'hold').exists() and time.time()<float((OUT/'end').read_text()):
        with (OUT/'next').open('r+') as h:
            fcntl.flock(h,fcntl.LOCK_EX)
            i=int(h.read())
            if i>=len(todo):break
            h.seek(0);h.write(str(i+1));h.truncate()
        t,s,n=todo[i]
        if (OUT/'native'/f'{t}-{s}.json').exists():continue
        try:play(t,s,n)
        except BaseException:
            traceback.print_exc()
            break
if __name__=='__main__':
    if len(sys.argv)==1:
        import subprocess
        from size_runtime import environment,AP,B
        cfg=environment(5)
        cfg['PYTHONPATH']+=os.pathsep+str(M/'multi181')
        ps=[]
        for k in range(int(os.environ.get('XC_WORKERS','10'))):
            with (OUT/f'capture-{k}.log').open('ab') as stream:
                p=subprocess.Popen([AP,'-Bu',str(Path(__file__).resolve()),str(k)],cwd=B/'rpent',env=cfg,
                        stdout=stream,stderr=stream,stdin=subprocess.DEVNULL)
                ps.append(p)
        (OUT/'capture.pids').write_text(json.dumps([p.pid for p in ps]))
        print([p.wait() for p in ps],flush=True)
    else:
        try:worker();os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
