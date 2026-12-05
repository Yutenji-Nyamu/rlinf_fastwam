import json,os,signal,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
names=['start_target_queue_1205.py','finish_target_errors_1205.py','review_destination_points.py']
targets=[]
for p in Path('/proc').glob('[0-9]*'):
 try:
  if p.stat().st_uid!=1003:continue
  cmd=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode()
  if str(B) in cmd and any(n in cmd for n in names):targets.append(int(p.name))
 except OSError:pass
for pid in targets:
 try:os.kill(pid,signal.SIGTERM)
 except ProcessLookupError:pass
count=0
for p in (D/'annotations').glob('*/episode_*.json'):
 label=json.loads(p.read_text());label['target_review_pending']='task_goal_v4: current high-level target and stage lifetime correction'
 tmp=p.with_suffix('.next');tmp.write_text(json.dumps(label,ensure_ascii=False,indent=2));tmp.replace(p);count+=1
record=dict(time=time.time(),stopped_pids=targets,labels_pending=count,reason='User corrected high-level target semantics; stop obsolete review, retain raw collection and prior labels')
(B/'results/task-goal-revision-1205.json').write_text(json.dumps(record));print(json.dumps(record))
