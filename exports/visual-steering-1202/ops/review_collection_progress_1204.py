"""Read actual completion, timeouts, active trials and label backlog for review."""
import collections,json,os,time
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
d=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
r=d/'natural-rollouts'
def read(p):return json.loads(p.read_text())
out={'time':time.time(),'waves':[], 'exit_codes':{},'recent_ended':[], 'recent_active':[]}
p=r/'parallel-runtime/waves.jsonl'
if p.exists():out['waves']=[json.loads(x) for x in p.read_text().splitlines()][-10:]
exits=sorted(r.glob('*/seed-*/policy/process-exit.json'),key=lambda p:p.stat().st_mtime,reverse=True)
out['exit_codes']=dict(collections.Counter(read(p)['returncode'] for p in exits))
for p in exits[:6]:
 trial=p.parent;s=read(trial/'collection.json') if (trial/'collection.json').exists() else None
 log=trial.parent/'policy.log'
 out['recent_ended'].append(dict(task=trial.parent.parent.name,seed=trial.parent.name,
  exit=read(p),summary=s,log_tail=log.read_text(errors='replace')[-1800:] if log.exists() else ''))
logs=sorted(r.glob('*/seed-*/policy.log'),key=lambda p:p.stat().st_mtime,reverse=True)
for p in logs:
 if (p.parent/'policy/process-exit.json').exists():continue
 rec=p.parent/'policy/native_steps/policy/steps.jsonl'
 rows=rec.read_text().splitlines() if rec.exists() else []
 out['recent_active'].append(dict(path=str(p),tail=p.read_text(errors='replace')[-1600:],
  actions=len(rows),first=json.loads(rows[0]) if rows else None,last=json.loads(rows[-1]) if rows else None))
 if len(out['recent_active'])==3:break
out['label_remaining']=read(d/'remaining-labels-1204.json') if (d/'remaining-labels-1204.json').exists() else None
out['missing_recent_logs']=[]
for p in sorted(d.glob('*finish*.log'),key=lambda p:p.stat().st_mtime,reverse=True)[:3]:
 out['missing_recent_logs'].append(dict(path=str(p),tail=p.read_text(errors='replace')[-1200:]))
print(json.dumps(out,ensure_ascii=False))
