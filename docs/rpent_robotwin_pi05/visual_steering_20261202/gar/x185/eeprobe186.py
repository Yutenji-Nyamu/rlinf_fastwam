"""Profile the exact EE commands in a clean physics + GPU planning worker without allocating another renderer."""
import os, sys, json, time, cProfile, pstats, hashlib
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
M=here.parent
G=M.parent
H=G/'handoff182'
ops=G.parents[2]/'ops'
sys.path[:0]=list(map(str,[M/'x185b128/evalext',M/'x185b128',M/'five182',M/'multi181',M/'baseline183',G/'eval182ext',G/'native141',M,ops]))
def run():
    t,seed,n,card=map(int,sys.argv[1:5])
    root=Path(sys.argv[5])
    label=sys.argv[6]
    assert card in (5,6) and str(card)==os.environ['CUDA_VISIBLE_DEVICES']
    assert json.loads(Path(os.environ['RLINF_OPENDW_GPU_SCOPE_MANIFEST']).read_text())['physical_gpu']==card
    script=ops/'cabinet_cpu_replay.py'
    s=script.read_text().split('def restore(seed):')[0]
    s=s[:s.index('os.environ.update(')]+s[s.index('# Mirror'):]
    s=s.replace('lazy_curobo.install_lazy_curobo=lambda:None','').replace('robot.CuroboPlanner=Empty','')
    ctx={'__name__':'__main__','__file__':str(script)}
    exec(compile(s,str(script),'exec'),ctx)
    ctx['enable']()
    from evalworker import trace,make,read,D,tasks
    row=read(D/'tasks'/tasks[t]/'bank.json')['by_seed'][str(seed)]
    x=np.load(H/'native186'/'scores'/str(t)/'5'/str(seed)/'tape.npz')
    ref=x['states'];world=x['world'];commands=x['commands']
    ep=make(t,seed,row['episode_info'])
    task=ep.task
    task.actor_pose=True
    task._update_render=lambda:None
    vals=[trace(ep)]
    def step(j):
        task.take_action(commands[j].copy(),action_type='ee')
        vals.append(trace(ep))
    for i in range(3):step(i)
    import torch
    torch.cuda.synchronize()
    (root/(label+'.warm')).touch()
    end=time.monotonic()+140
    while not (root/'go').exists():
        if time.monotonic()>end:raise TimeoutError()
        time.sleep(.08)
    cp=cProfile.Profile()
    profile=label.endswith('-0')
    if profile:cp.enable()
    tic=time.monotonic()
    for i in range(3,n+3):step(i)
    torch.cuda.synchronize()
    elapsed=time.monotonic()-tic
    if profile:
        cp.disable()
        cp.dump_stats(str(root/(label+'.pstats')))
    st,wo=map(np.array,zip(*vals))
    result=dict(t=t,seed=seed,steps=n,label=label,elapsed=elapsed,begin=tic,finish=tic+elapsed,
        state_max=float(np.max(np.abs(st-ref[:len(st)]))),world_max=float(np.max(np.abs(wo-world[:len(wo)]))),
        state_hash=hashlib.sha256(st.tobytes()).hexdigest(),peak_mib=torch.cuda.max_memory_reserved()/2**20)
    (root/(label+'.json')).write_text(json.dumps(result))
    print('ok',result,flush=True)

if __name__=='__main__':
    run()
    os._exit(0)
