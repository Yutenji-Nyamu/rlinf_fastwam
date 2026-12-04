"""Resume only prior transport/time-limit failures, retaining the same annotation method."""
import json,os,subprocess,time
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
d=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
script=b/'data/robotwin50_annotate.py';compile(script.read_text(),str(script),'exec')
check=subprocess.run(['pgrep','-afu',str(os.getuid()),str(script)],text=True,capture_output=True)
if check.returncode==0:raise RuntimeError('Existing annotation worker; retain it and inspect before starting another')
last={}
for line in (d/'annotation-all.log').read_text().splitlines():
    if not line.startswith('{'):continue
    row=json.loads(line);episode=int(str(row['episode']).replace('episode_',''))
    last[(row['task'],episode)]=row
retry=[];pending=[]
for (task,episode),row in last.items():
    path=d/'annotations'/task/f'episode_{episode:06d}.json'
    if path.exists() and not json.loads(path.read_text()).get('visual_semantics_pending'):continue
    item=dict(task=task,episode=episode,error=row.get('error',''))
    if any(text in item['error'] for text in ('workspace routing discovery failed','did not finish within','urlopen error')):retry.append(item)
    else:pending.append(item)
assert len(retry)==456 and len(pending)==94
request=d/'transport-retry-1204.json';request.write_text(json.dumps(retry,indent=2))
(d/'semantic-review-1204.json').write_text(json.dumps(pending,indent=2))
env={**os.environ,**json.loads((b/'inference-environment.json').read_text()),'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
cmd=['/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/bin/python','-uB',str(script),'--root',str(d),'--source-cache',str(b/'robotwin-source-cache'),'--request-list',str(request),'--workers','4']
with (d/'annotation-transport-retry-1204.log').open('w') as log:
    proc=subprocess.Popen(cmd,cwd=b/'rpent',env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
receipt=dict(time=time.time(),pid=proc.pid,retry_episodes=len(retry),semantic_review=len(pending),cuda_visible_devices='',workers=4,command=cmd)
(d/'annotation-transport-retry-1204-launch.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))
