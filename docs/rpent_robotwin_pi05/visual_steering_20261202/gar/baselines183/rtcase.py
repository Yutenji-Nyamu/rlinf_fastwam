"""Common reset and telemetry for the frozen clean cabinet bank."""
import os,sys,json,hashlib,gc,traceback
from pathlib import Path
import numpy as np

TASK="put_object_cabinet"
BANK_SHA="04b6953956d718cbc7c6c6b147bfa02be246da4bc11c9083ea374fa03f6fad8f"
SIDES=("left","right")
def bankfile():
    return Path(os.environ["RT2_BANK"])
def bank():
    from size_official_cohort import digest
    b=json.loads(bankfile().read_bytes())
    assert b["task"]==TASK and len(set(b["seeds"]))==192
    assert digest(b["by_seed"])==b["sha256"]==BANK_SHA
    return b
def state(task):
    robot=task.robot
    ee=np.array([[*task.get_arm_pose(side),getattr(robot,'get_'+side+'_gripper_val')()] for side in SIDES])
    tcp=np.array([getattr(robot,'get_'+s+'_tcp_pose')()for s in SIDES])
    assert np.allclose(np.linalg.norm(ee[:,:3]-tcp[:,:3],axis=-1),.12,atol=1e-5)
    return ee,tcp
def report(task,ep):
    obs=ep.env._robot_state(ep.sub)
    q=obs['qpos_target14']
    # Privileged telemetry for post-hoc inspection only. Never sent as a model input.
    return np.r_[q,obs['arm_qpos_real12'],state(task)[1].ravel(),task.object.get_pose().p,
                 task.cabinet.get_functional_point(0)[:3],task.robot.get_normal_real_gripper_val()]
def view(task):
    rgb=task.get_obs()['observation']
    return np.stack([rgb[s+'_camera']['rgb'] for s in ('head','left','right')])
def cpu_scene(b,seed):
    from world182 import make
    row=b['by_seed'][str(seed)]
    ep=make(0,seed,row['episode_info'])
    t=ep.task
    assert t.get_info()==row['episode_info']
    assert np.allclose([t.object.get_pose().p,t.cabinet.get_functional_point(0)[:3]],row['initial_xyz'],atol=.002,rtol=0)
    return ep
def released(ep):
    ep.env.offload(clear_cache=False)
    owner=getattr(ep.env,'env',None)
    if hasattr(owner,'env_thread_pool'):owner.env_thread_pool.shutdown(wait=True)
def reset(b,seed):
    from types import SimpleNamespace
    from worker181 import reset_env
    manifest=json.loads(Path(os.environ['RLINF_OPENDW_GPU_SCOPE_MANIFEST']).read_text())
    assert manifest['physical_gpu'] in (5,6) and os.environ['CUDA_VISIBLE_DEVICES']==str(manifest['physical_gpu'])
    assert manifest['marker_path']==os.environ['LD_PRELOAD']
    env,sub,task,limit=reset_env(b,seed,b['by_seed'][str(seed)])
    return SimpleNamespace(env=env,sub=sub,task=task,limit=limit)
def cpu_inputs(folder,seeds):
    from world182 import init
    init()
    b=bank()
    folder.mkdir(parents=True,exist_ok=True)
    for seed in seeds:
        root=bankfile().parent/'episodes'/('seed-'+str(seed))
        prior=json.loads((root/'result.json').read_bytes())
        assert prior['sha256']==BANK_SHA and prior['seed']==seed and prior['language']==b['by_seed'][str(seed)]['text']
        with np.load(root/'rgb.npz',allow_pickle=False)as data:rgb=data['rgb'][0]
        ep=cpu_scene(b,seed)
        try:
            ee,tcp=state(ep.task)
            print(seed,rgb.shape,ee.round(3).tolist(),prior['success'])
            np.savez_compressed(folder/(str(seed)+'.npz'),ee=ee,tcp=tcp,rgb=rgb,text=prior['language'])
            np.save(folder/(str(seed)+'-diag.npy'),report(ep.task,ep))
        finally:released(ep)
if __name__=='__main__':
    try:
        cpu_inputs(Path(sys.argv[1]),list(map(int,sys.argv[2:])))
        sys.stdout.flush();os._exit(0)
    except BaseException:
        traceback.print_exc();sys.stderr.flush();os._exit(1)
