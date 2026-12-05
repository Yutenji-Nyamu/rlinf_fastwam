"""Compare lazy QPOS replay with a retained native rollout, then exercise cuRobo."""
import json,os,subprocess,sys,time
from pathlib import Path
import numpy as np
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50/natural-rollouts')
sys.path.insert(0,str(B/'rpent'))
from robots.robotwin.lazy_curobo import install_lazy_curobo
assert install_lazy_curobo()
from robots.robotwin.env_server import make_env

def memory():
 lines=subprocess.check_output(['nvidia-smi','-i',os.environ['CUDA_VISIBLE_DEVICES'],'--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True).splitlines()
 return next(float(l.split(',')[1]) for l in lines if int(l.split(',')[0])==os.getpid())

source=None
for p in sorted((D/'grab_roller').glob('seed-*/done.json')):
 if json.loads(p.read_text())['status']=='natural_success':
  candidates=sorted((p.parent/'policy').rglob('step-*.npz'))
  if len(candidates)>=20:source=p.parent;break
assert source, 'Need a retained successful grab_roller tape'
seed=int(source.name.split('-')[1]);start=time.time()
env=make_env('grab_roller','demo_clean',seed,os.environ['ROBOTWIN_ASSETS_PATH'],400)
try:
 env.reset(env_seeds=[seed]);sub=env._sub_env(0);task=sub.task;robot=task.robot
 out=dict(time=time.time(),task='grab_roller',seed=seed,source=str(source),init_seconds=time.time()-start,
  memory_before_planning_mib=memory(),planners_initialized=[robot.left_planner._rpent_initialized,robot.right_planner._rpent_initialized])
 first=np.load(candidates[0],allow_pickle=False);obs=task.get_obs()['observation']
 out['initial_image_mae']={name:float(np.abs(first[name].astype(float)-obs[cam]['rgb']).mean()) for name,cam in [('head','head_camera'),('left_wrist','left_camera'),('right_wrist','right_camera')]}
 errors=[]
 for p in candidates[:20]:
  saved=np.load(p,allow_pickle=False);before=env._robot_state(sub)
  errors.append(float(np.max(np.abs(before['qpos_target14']-saved['qpos_target14']))))
  env.step(saved['action14'])
 out['replay_actions']=20;out['state_max_error']=max(errors);out['memory_after_qpos_mib']=memory()
 out['planners_after_qpos']=[robot.left_planner._rpent_initialized,robot.right_planner._rpent_initialized]
 assert not any(out['planners_after_qpos']), 'QPOS unexpectedly used the geometric planner'
 assert out['state_max_error']<1e-4, out['state_max_error']
 # This same-pose request tests deferred initialization and the original solver.
 tcp=robot.get_left_tcp_pose();started=time.time()
 result=robot.left_plan_path(tcp)
 out['planning_seconds']=time.time()-started;out['planning_status']=result['status']
 out['memory_after_planning_mib']=memory();out['planners_after_plan']=[robot.left_planner._rpent_initialized,robot.right_planner._rpent_initialized]
 out['actor_fields']={name:dict(type=type(value).__name__,fields=list(vars(value))) for name,value in vars(task).items() if callable(getattr(value,'get_functional_point',None))}
 assert robot.left_planner._rpent_initialized and result['status']=='Success'
 (B/'results/lazy-curobo-probe-1205.json').write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)
finally:env.close()
