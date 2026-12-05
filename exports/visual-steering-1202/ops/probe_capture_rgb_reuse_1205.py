import json,os,subprocess,sys,time
from pathlib import Path
import numpy as np
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50/natural-rollouts')
sys.path.insert(0,str(B/'rpent'))
out=B/'results/capture-reuse-probe-1205';out.mkdir(exist_ok=True)
source=next(p.parent for p in sorted((D/'grab_roller').glob('seed-*/done.json')) if json.loads(p.read_text())['status']=='natural_success')
files=sorted((source/'policy/native_steps/policy').glob('step-*.npz'))[:20]
actions=np.stack([np.load(p,allow_pickle=False)['action14'] for p in files]);seed=int(source.name.split('-')[1])
if len(sys.argv)>1:
 from robots.robotwin.env_server import make_env
 flag=sys.argv[1];smoke=flag=='integer-actor'
 root=out/('integer-actor' if smoke else 'reuse' if flag=='1' else 'original');root.mkdir(exist_ok=True)
 (root/'phase.json').write_text(json.dumps(dict(phase='policy',instruction='replay same retained expert actions')))
 os.environ['RPENT_RECOVERY_RECORD_DIR']=str(root);os.environ['RPENT_REUSE_CAPTURE_RGB']='1' if smoke else flag
 env=make_env('handover_block' if smoke else 'grab_roller','demo_clean',seed,os.environ['ROBOTWIN_ASSETS_PATH'],400)
 try:
  env.reset(env_seeds=[seed])
  tape=np.asarray([env._robot_state(env._sub_env(0))['qpos_target14']]) if smoke else actions
  t=time.perf_counter();env.chunk_step(tape,return_all_frames=True)
  result=dict(seconds=time.perf_counter()-t,actions=len(tape))
  steps=sorted((root/'policy').glob('step-*.npz'));assert len(steps)==len(tape)
  with np.load(steps[-1],allow_pickle=False) as data:
   scene=json.loads(data['scene_points_json'].tobytes());assert scene
   result['actor_count']=len(scene)
  (root/'timing.json').write_text(json.dumps(result));print(json.dumps(result),flush=True)
 finally:env.close()
 raise SystemExit(0)
for flag in ['integer-actor','0','1']:
 subprocess.run([sys.executable,'-uB',__file__,flag],check=True,timeout=300,env=os.environ.copy())
times=[json.loads((out/name/'timing.json').read_text())['seconds'] for name in ['original','reuse']]
records=[sorted((out/name/'policy').glob('step-*.npz')) for name in ['original','reuse']]
assert len(records[0])==len(records[1])==20
errors=[];image_mae={k:[] for k in ['head','left_wrist','right_wrist']}
for a,b in zip(*records):
 with np.load(a,allow_pickle=False) as x,np.load(b,allow_pickle=False) as y:
  for k in ['qpos_target14','action14','after_qpos_target14']:errors.append(float(np.abs(x[k]-y[k]).max()))
  for k in image_mae:image_mae[k].append(float(np.abs(x[k].astype(float)-y[k]).mean()))
  assert 'scene_points_json' in y
max_state=max(errors);max_image={k:max(v) for k,v in image_mae.items()}
assert max_state<1e-5 and max(max_image.values())<1.0
result=dict(time=time.time(),actions=20,original_seconds=times[0],reuse_seconds=times[1],state_action_max_error=max_state,image_mae_max=max_image,
 scene_points_recorded=True,source=str(source),passed=True)
(B/'results/capture-rgb-reuse-1205.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
