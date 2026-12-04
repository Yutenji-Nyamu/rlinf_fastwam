"""Wait for the two disjoint earlier retry jobs, then continue only missing episodes."""
import json,os,subprocess,time
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56');d=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
def active(pid):
 p=Path(f'/proc/{pid}')
 try:return 'robotwin50_annotate.py' in (p/'cmdline').read_text() and (p/'stat').read_text().split()[2]!='Z'
 except FileNotFoundError:return False
old=[json.loads((d/f'annotation-{n}-retry-1204-launch.json').read_text())['pid'] for n in ['transport','semantic']]
while any(active(pid) for pid in old):time.sleep(15)
env={**os.environ,**json.loads((b/'inference-environment.json').read_text()),'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
cmd=['/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/bin/python','-uB',str(b/'data/robotwin50_annotate.py'),
     '--root',str(d),'--source-cache',str(b/'robotwin-source-cache'),'--resume-evidence','--workers','4','--timeout','600']
while True:
 missing=[dict(task=p.parent.name,episode=int(p.stem.split('_')[-1])) for p in (d/'requests').glob('*/episode_*.json') if not (d/'annotations'/p.parent.name/p.name).exists()]
 (d/'remaining-labels-1204.json').write_text(json.dumps(dict(time=time.time(),remaining=missing),indent=2))
 if not missing:break
 r=subprocess.run(cmd,cwd=b/'rpent',env=env)
 if r.returncode:time.sleep(30)
print(json.dumps(dict(time=time.time(),event='all_expert_labels_complete')))
