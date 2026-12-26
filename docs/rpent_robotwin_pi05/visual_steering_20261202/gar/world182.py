"""Native action replay. CPU only, no rendering, no teacher planning or learned judge."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from contextlib import contextmanager
import sys,os,time,json,gc
import numpy as np
A=Path(__file__).resolve().parent
M=A.parent
D=M/'multi181'
tasks=json.loads((D/'order.json').read_bytes())[:5]
objects=[('object','cabinet'),('box','target_box'),('can','basket'),('object1','object2','plasticbox'),('scanner','object')]
def read(p):return json.loads(p.read_bytes())
def write(p,r):
    p.parent.mkdir(parents=True,exist_ok=True)
    dest=p.with_name(p.name+f'.{os.getpid()}.tmp')
    dest.write_text(json.dumps(r,ensure_ascii=False));dest.replace(p)
def root(t,i):return A/'normal'/str(t)/str(i)
def init():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['VK_DRIVER_FILES']=='/dev/null'
    from cabinet_preview75 import api
    return api()
def make(t,seed,params,with_rgb=False):
    from robotwin.envs import vector_env as vector
    from robots.robotwin.env_server import make_env
    name=tasks[t]
    limit=int(vector.load_task_config('_eval_step_limit')[name])
    def setup(s):
        assert s.task_name==name and s.env_seed==seed
        s.close();s.task=vector.class_decorator(name)
        s.episode_info_list=[dict(params)]
    with patch.object(vector.SubEnv,'setup_task',setup):
        env=make_env(name,'demo_clean',seed,os.environ['ROBOTWIN_ASSETS_PATH'],limit)
        if with_rgb:env.reset(env_idx=[0],env_seeds=[seed])
        else:
            sub=env._sub_env(0);sub.reset(env_seed=seed)
            sub.task.get_info()
            env._initialize_native_evaluator_state(sub)
            sub.task.get_obs=lambda:{}
    sub=env._sub_env(0)
    assert sub.env_seed==seed
    task=sub.task
    return SimpleNamespace(env=env,sub=sub,task=task,t=t)
def state(ep):
    return ep.env._robot_state(ep.sub)
def world(ep):
    s=state(ep);task=ep.task
    pts=[getattr(task,k).get_pose().p for k in objects[ep.t]]
    return np.asarray(s['qpos_target14'],dtype='f'),np.array([*pts,s['left_tcp_pose'][:3],s['right_tcp_pose'][:3]],dtype='f')
def close(ep):
    ep.env.offload(clear_cache=False)
    if hasattr(ep.env,'env')and hasattr(ep.env.env,'env_thread_pool'):ep.env.env.env_thread_pool.shutdown(wait=True)
def play(t,i,cmd,meta=None,persist=False):
    if not meta:meta=read(root(t,i)/'meta.json')
    ep=make(t,meta['seed'],meta['params'])
    task=ep.task
    try:
        labels=task.get_info()
        q,w=world(ep);Q,W=[q],[w]
        for a in cmd:
            task.take_action(np.array(a,dtype=np.float64),action_type='qpos')
            q,w=world(ep);Q.append(q);W.append(w)
            if task.eval_success:break
        success=bool(task.eval_success);n=len(Q)-1
        for _ in range(200):task.scene.step()
        stable=bool(task.check_success())
        _,later=world(ep)
        info=dict(t=t,i=i,seed=meta['seed'],n=n,full=len(cmd),success=success,stable=stable,
                  info_ok=labels==meta['params'],drift=float(np.max(abs(later[:-2]-W[-1][:-2]))))
        return info,dict(q=np.stack(Q),w=np.stack(W),after=later,act=np.array(cmd[:n],float))
    finally:close(ep)
def base(t,i):
    start=time.monotonic();out=root(t,i)
    if (out/'test.json').exists():return
    raw=np.load(out/'q.npy')
    info,physical=play(t,i,raw[1:])
    info['elapsed']=round(time.monotonic()-start,3)
    info['cmd_err']=float(abs(raw[:info['n']+1]-physical['q']).max())
    print(info,flush=True)
    np.savez_compressed(out/'base.npz',**physical)
    write(out/'test.json',info)
if __name__=='__main__':
    import traceback
    init()
    try:
        t=int(sys.argv[1])
        for i in map(int,sys.argv[2:]):base(t,i)
        os._exit(0)
    except BaseException:traceback.print_exc();os._exit(1)
