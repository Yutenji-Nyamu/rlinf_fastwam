import json,os,subprocess,tarfile,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
with tarfile.open(B/'after-visual-1204.tar') as tar:
 for m in tar:
  p=B/m.name;assert m.isfile() and p.resolve().is_relative_to(B)
  data=tar.extractfile(m).read().replace(b'\r\n',b'\n')
  if m.name.endswith('.py'):compile(data,m.name,'exec')
  if p.exists() and not (B/'results'/(p.name+'.before-terminal-1204')).exists():
   (B/'results'/(p.name+'.before-terminal-1204')).write_bytes(p.read_bytes())
  p.write_bytes(data)
env={**os.environ,'CUDA_VISIBLE_DEVICES':'','JAX_PLATFORMS':'cpu','OMP_NUM_THREADS':'2'}
python='/home/chenyiteng/venvs/rlinf-7d07-openpi-robotwin/bin/python'
subprocess.run([python,'-uB',str(B/'ops/terminal_grpo_queue_1204.py'),'stage'],env=env,check=True)
subprocess.run([python,'-uB',str(B/'ops/check_terminal_recipe_1204.py')],env=env,check=True)
subprocess.run(['bash','-n',str(B/'training/launch_sft.sh')],check=True)
proof=dict(time=time.time(),state='armed_after_visual_sft_and_50_task_evaluation',
 recipe='/home/chenyiteng/deployment-20261204/bottle-terminal-fp32-56/prepared.json',
 hook=str(B/'training/launch_sft.sh'),cpu_check_passed=True,
 current_grpo_unchanged=True,gpu_jobs_started=0)
(B/'results/terminal-grpo-queued-1204.json').write_text(json.dumps(proof,indent=2));print(json.dumps(proof))
