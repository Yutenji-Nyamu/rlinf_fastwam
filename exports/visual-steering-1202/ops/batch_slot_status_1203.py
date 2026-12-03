"""Compact read-only status of this batch probe and the existing GRPO owner."""
import json,time,subprocess
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
s=b/'slot-08-1203'
out={'time':time.time()}
for name in ('queued','ready','started','released','result'):
 p=s/f'{name}.json'
 if p.exists():out[name]=json.loads(p.read_text())
for name in ('progress','sweep-summary'):
 p=b/'training/runs/global-batch-1203'/f'{name}.json'
 if p.exists():
  value=json.loads(p.read_text());rows=value if isinstance(value,list) else value['results']
  out[name]=[{k:v for k,v in row.items() if k in ('global_batch_size','micro_batch_size','mean_seconds','samples_per_second','failed','returncode')} for row in rows]
checkpoints=Path('/home/chenyiteng/results/bottle-time256-56/bottles-stage-grpo/checkpoints')
out['latest_checkpoint']=max((json.loads(p.read_text()) for p in checkpoints.glob('global_step_*/dojo-complete.json')),key=lambda x:x['step'])
p=s/'batch-sweep.log'
if p.exists():out['log_tail']=p.read_text(errors='replace')[-1400:]
out['gpu']=subprocess.check_output(['nvidia-smi','-i','5,6','--query-gpu=index,memory.used,utilization.gpu,power.draw','--format=csv,noheader'],text=True)
print(json.dumps(out))
