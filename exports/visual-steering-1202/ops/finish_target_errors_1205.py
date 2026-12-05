"""After the existing full review, retry transport errors and escalate unresolved semantics once."""
import json,os,subprocess,sys,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
sys.path.insert(0,str(B/'data'))
from review_versions import review_is_current
receipt=B/'results/target-error-finisher-1205.json'
env={**os.environ,**json.loads((B/'inference-environment.json').read_text()),'CUDA_VISIBLE_DEVICES':'','PYTHONPATH':str(B/'rpent'),'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
if os.environ.get('RPENT_FINISH_TARGET_ERRORS')!='1':
 parent=json.loads((B/'results/target-review-queue-1205.json').read_text())['pid']
 with (B/'results/target-error-finisher-1205.log').open('w') as log:
  p=subprocess.Popen(['/usr/bin/python3','-uB',str(B/'ops/finish_target_errors_1205.py')],env={**env,'RPENT_FINISH_TARGET_ERRORS':'1','RPENT_REVIEW_PARENT':str(parent)},stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 receipt.write_text(json.dumps(dict(time=time.time(),state='waiting_for_existing_review',pid=p.pid,parent=parent)))
 print(receipt.read_text())
else:
 parent=Path('/proc')/os.environ['RPENT_REVIEW_PARENT']
 while parent.exists():
  try:
   if b'start_target_queue_1205.py' not in (parent/'cmdline').read_bytes():break
  except FileNotFoundError:break
  time.sleep(30)
 contact=B/'results/contact-generalization-1205.json'
 if contact.exists():
  contact_pid=json.loads(contact.read_text()).get('pid')
  while contact_pid and (Path('/proc')/str(contact_pid)).exists():
   try:
    if b'start_contact_generalization_1205.py' not in (Path('/proc')/str(contact_pid)/'cmdline').read_bytes():break
   except FileNotFoundError:break
   time.sleep(30)
 configs={c['name']:c for c in json.loads((D/'source_manifest.json').read_text())['sources']}
 entry="import sys,runpy;sys.path.append('/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/lib/python3.11/site-packages');runpy.run_path("+repr(str(B/'data/review_destination_points.py'))+",run_name='__main__')"
 attempts=[]
 for model,semantic in [('gpt-6.1-terra',False),('gpt-6.1-sol',True)]:
  tasks=set()
  for label in (D/'annotations').glob('*/episode_*.json'):
   p=D/'target-review-1205'/label.parent.name/label.name
   r=json.loads(p.read_text()) if p.exists() else dict(task=label.parent.name,episode=int(label.stem.split('_')[-1]),status='missing')
   if review_is_current(r,json.loads(label.read_text()),configs[label.parent.name]):continue
   is_semantic=r.get('status')=='needs_frames'
   if not semantic and is_semantic:continue
   backup=p.with_suffix(f'.before-finisher-{model}.json');backup.parent.mkdir(exist_ok=True)
   if not backup.exists():backup.write_text(json.dumps(r,ensure_ascii=False,indent=2))
   r['attempt']=1;r['escalation_reason']='One recorded post-queue retry; keep unresolved labels pending'
   p.write_text(json.dumps(r,ensure_ascii=False));tasks.add(label.parent.name)
  if not tasks:continue
  cmd=['/home/chenyiteng/venvs/rlinf-7d07-openpi-robotwin/bin/python','-uB','-c',entry,'--root',str(D),'--workers','4','--tasks',*sorted(tasks),'--model',model]
  result=subprocess.run(cmd,env=env,cwd=B/'rpent',check=False)
  attempts.append(dict(model=model,tasks=sorted(tasks),returncode=result.returncode))
 labels=list((D/'annotations').glob('*/episode_*.json'));pending=[]
 for label in labels:
  p=D/'target-review-1205'/label.parent.name/label.name;r=json.loads(p.read_text()) if p.exists() else {}
  if not review_is_current(r,json.loads(label.read_text()),configs[label.parent.name]):pending.append(dict(task=label.parent.name,episode=label.name,status=r.get('status','missing'),error=r.get('error')))
 done=dict(time=time.time(),state='complete' if len(labels)==2500 and not pending else 'needs_specific_review',episodes=len(labels),reviewed=len(labels)-len(pending),pending=pending,attempts=attempts)
 if done['state']=='complete':
  done['version']='task_goal_v4'
  (D/'TARGET_REVIEW_COMPLETE.json').write_text(json.dumps(done))
  (D/'TASK_GOAL_V4_COMPLETE.json').write_text(json.dumps(done))
 receipt.write_text(json.dumps(done,ensure_ascii=False,indent=2));print(json.dumps(done,ensure_ascii=False))
