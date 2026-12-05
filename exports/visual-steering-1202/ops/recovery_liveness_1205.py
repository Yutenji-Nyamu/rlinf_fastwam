"""Inspect owned recovery progress without querying or resetting live environments."""
import json,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');rows=[]
for proc in Path('/proc').glob('[0-9]*'):
 try:
  if proc.stat().st_uid!=1003:continue
  argv=(proc/'cmdline').read_bytes().decode().split('\0')
  if not any(x.endswith('/behavior_recovery_smoke.py') for x in argv):continue
  folder=Path(argv[argv.index('--output-dir')+1]);files=sorted([p for p in folder.glob('*') if p.is_file()],key=lambda p:p.stat().st_mtime,reverse=True)
  rows.append(dict(pid=int(proc.name),task=folder.parent.parent.name,seed=folder.parent.name,attempt=folder.name,
   latest=[dict(file=p.name,bytes=p.stat().st_size,age_s=round(time.time()-p.stat().st_mtime,1)) for p in files[:4]],
   program_generated=(folder/'teacher.py').exists(),program_executed=(folder/'teacher_program.executed.py').exists()))
 except (OSError,ValueError):pass
result=dict(time=time.time(),active=len(rows),rows=rows)
(B/'results/recovery-liveness-1205.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
