import json
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
N=Path('/home/chenyiteng/deployment-20261204/bottle-terminal-fp32-56')
files={name:B/'results'/name for name in ['current-delivery-1204.json','point-role-audit-1204.json',
 'two-point-semantics-1204.json','terminal-grpo-queued-1204.json','collection-parallel-v2-restart-1204.json']}
files.update({'terminal-grpo-prepared-1204.json':N/'prepared.json','terminal-grpo-cpu-check-1204.json':N/'cpu-terminal-check.json',
 'render-cost-1204.json':B/'results/render-cost-1204/result.json'})
out={name:json.loads(p.read_text()) for name,p in files.items()}
p=B/'results/collection-parallel-v2-status-1204.json'
status=json.loads(p.read_text());status.pop('active');status.pop('recovery_active')
out[p.name]=status
dest=B/'results/round-delivery-1204.json';dest.write_text(json.dumps(out,ensure_ascii=False))
print(dest, dest.stat().st_size)
