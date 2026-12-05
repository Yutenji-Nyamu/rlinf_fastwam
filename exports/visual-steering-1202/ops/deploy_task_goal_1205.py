"""Deploy the reviewed point contract to offline and both RPent entry points."""
import json,os,shutil,subprocess,tarfile,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
with tarfile.open(B/'task-goal-update-1205.tar.gz') as archive:
 for item in archive.getmembers():
  assert item.isfile() and not Path(item.name).is_absolute() and '..' not in Path(item.name).parts
 archive.extractall(B)
for repo in ('rpent','rpent-latest'):
 for name in ('visual_guidance.py','agent_tools.py'):
  shutil.copyfile(B/'inference'/name,B/repo/'robots/robotwin'/name)
 shutil.copyfile(B/'inference/test_agent_tools.py',B/repo/'tests/unit_tests/robots/robotwin/test_guided_stage_tools.py')
env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
dp='/home/chenyiteng/venvs/rlinf-7d07-openpi-robotwin/bin/python'
ap='/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/bin/python'
checks=[]
for repo in ('rpent','rpent-latest'):
 p=subprocess.run([ap,'-m','pytest','-q','tests/unit_tests/robots/robotwin/test_guided_stage_tools.py'],cwd=B/repo,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
 checks.append(dict(name=repo,returncode=p.returncode,output=p.stdout));print(p.stdout,flush=True)
p=subprocess.run([dp,'-m','pytest','-q','data/test_stage_point_lifetime.py','data/test_stage_point_geometry.py','data/test_task_goal_geometry.py','data/test_shake_targets.py','data/test_refine_receiver_stage.py'],cwd=B,env={**env,'PYTHONPATH':str(B/'data')+':'+str(B/'inference')},text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
checks.append(dict(name='data_geometry_lifetime',returncode=p.returncode,output=p.stdout));print(p.stdout,flush=True)
receipt=dict(time=time.time(),checks=checks,live_apply='new agent process and every subsequent offline render')
(B/'results/task-goal-deploy-1205.json').write_text(json.dumps(receipt,indent=2));assert all(c['returncode']==0 for c in checks)
