"""CPU-only RoboTwin drawer recording for the external RoboScope render service.
Point PYTHONPATH to the pinned, unmodified RoboScope-Kit benchmarks/robotwin module.
"""
from pathlib import Path
from types import SimpleNamespace
import os, sys, json, importlib, time, hashlib
import numpy as np


class Frames:
    camera_names=('head_camera','left_camera','right_camera')
    def reset(self,spec):
        self.spec=spec
    def close(self):
        pass


def setup(client):
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and os.environ.get("VK_DRIVER_FILES") == '/dev/null'
    from sim_cpu79 import prepare_physics
    prepare_physics()
    import roboscope_robotwin_render as scope
    import sapien
    import sapien.wrapper.urdf_loader as ur
    from size_solver_cache import enable
    from cabinet_experiment import B
    from size_eval_episode import make_env
    from robots.robotwin import lazy_curobo
    from robotwin.envs.robot import robot
    class Empty:
        def __init__(self,*a,**k):pass
        def plan_grippers(self,now_val,target_val):
            return dict(num_step=200,per_step=(target_val-now_val)/200,result=np.linspace(now_val,target_val,200))
    lazy_curobo.install_lazy_curobo=lambda:None
    robot.CuroboPlanner=Empty
    base=importlib.import_module("robotwin.envs._base_task")
    root=Path(base.__file__).resolve().parents[1]
    sys.modules["envs._base_task"]=base
    sys.modules["envs.camera.camera"]=importlib.import_module("robotwin.envs.camera.camera")
    scope._install_expert_planner_stub=lambda root:None
    scope.install_worker(root,None)
    scope._client=client
    ur.RenderMaterial=sapien.render.RenderMaterial
    ur.RenderTexture2D=sapien.render.RenderTexture2D
    enable()
    return scope


def restore(seed):
    from cabinet_experiment import B,read
    from size_eval_episode import make_env
    from size_screened_reset import setup_context
    bank=read(B/'public/cabinet-train-origin192-v1.json')
    with setup_context(bank,seed,True):
        env=make_env('put_object_cabinet',"demo_clean",seed,os.environ["ROBOTWIN_ASSETS_PATH"],700)
        sub=env._sub_env(0)
        sub.reset(env_seed=seed)
        sub.task.get_info()
        env._initialize_native_evaluator_state(sub)
    return SimpleNamespace(sub=sub,task=sub.task,env=env)


def capture(dest,episodes,host,scope):
    from sim_cpu79 import attach,save
    from cabinet_release75 import action_plan
    from size_eval_episode import points
    from size_runtime import EVALUATION
    dataset=EVALUATION/'cabinet-placement75-route-only-44500-cabinet-train-origin192-v1/formal/A'
    dest.mkdir(parents=True,exist_ok=True)
    for seed in episodes:
        case=dataset/f'seed-{seed}'
        folder=dest/str(seed)
        folder.mkdir()
        commands=action_plan(case).astype(np.float64)
        with np.load(case/'scorer.npz') as f:
            reference=f['step_xyz_tcp_grip_qpos'][:,1:7]
        start=time.monotonic()
        ep=restore(seed)
        task=ep.task
        task.get_obs=lambda:{}
        counts,_,_,trace=attach(task,'both',False)
        prepared=time.monotonic()
        save(folder/'events.json',host.spec)
        bodies,cameras,steps=[],[],[]
        marks=sorted(int(path.stem.split('-')[-1])for path in case.glob('input-*.npz'))
        print('spec',len(host.spec['events']),'starts',marks)
        for j,command in enumerate(commands):
            if (j in marks if marks else j%50==0):
                task._update_render()
                bodies.append(scope.entity_poses(task.scene).copy())
                cameras.append(task.cameras.poses.copy())
                steps.append(j)
            task.take_action(command,action_type='qpos')
            diff=float(abs(points(task).ravel()-reference[j]).max())
            assert diff==0,(seed,j,diff)
        assert steps==marks and len(commands)==len(reference)
        assert bool(task.eval_success)==json.loads((case/'result.json').read_bytes())['native_success']
        assert counts['scores']==counts['ticks']>0
        np.savez(folder/'frames.npz',bodies=bodies,cameras=cameras,steps=steps)
        elapsed=time.monotonic()-prepared
        print(seed,len(commands),len(steps),bodies[0].shape,cameras[0].shape,prepared-start,elapsed)
        save(folder/'summary.json',dict(seed=seed,n=len(commands),steps=steps,prepare=prepared-start,execution=elapsed,bodies=len(bodies[0]),won=bool(task.eval_success),ticks=counts['ticks'],trace=trace.hexdigest()))
        ep.env.offload(clear_cache=True)


def dispatch(idx,root,seeds,host,scope):
    with (root/f'capture-{idx}.log').open('wb')as f:
        os.dup2(f.fileno(),1)
        os.dup2(f.fileno(),2)
        capture(root,seeds,host,scope)


def survey(root,lanes,seeds):
    import multiprocessing
    from collections import Counter
    from sim_cpu79 import save
    started=time.monotonic()
    host=Frames()
    scope=setup(host)
    if not seeds:
        from cabinet_experiment import B,read
        seeds=read(B/'public/cabinet-train-origin192-v1.json')['seeds']
    assert len(list(Path('/proc/self/task').iterdir()))==1
    root.mkdir(parents=True)
    mp=multiprocessing.get_context('fork')
    jobs=[mp.Process(target=dispatch,args=(i,root,seeds[i::lanes],host,scope))for i in range(lanes)]
    ready=time.monotonic()
    for p in jobs:p.start()
    for p in jobs:p.join()
    assert all(p.exitcode==0 for p in jobs),[i for i,p in enumerate(jobs)if p.exitcode!=0]
    totals=Counter()
    variants={}
    specs=set()
    for seed in seeds:
        folder=root/str(seed)
        data=json.loads((folder/'summary.json').read_bytes())
        for k in ('won','n','ticks'):totals[k]+=data[k]
        totals['images']+=len(data['steps'])*3
        spec=json.loads((folder/'events.json').read_bytes())
        specs.add(spec['digest'])
        for i,event in enumerate(spec['events']):
            digest=hashlib.sha256(json.dumps(event,sort_keys=True).encode()).hexdigest()
            variants.setdefault(i,set()).add(digest)
    report=dict(startup=ready-started,elapsed=time.monotonic()-ready,lanes=lanes,episodes=len(seeds),
        **totals,unique=len(specs),events=len(variants),variable={i:len(s)for i,s in variants.items()if len(s)>1})
    print(report)
    save(root/'survey.json',report)


if __name__=='__main__':
    survey(Path(sys.argv[1]),int(sys.argv[2]),list(map(int,sys.argv[3:])))
