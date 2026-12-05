import json,time,os
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');rows=[]
for p in Path('/proc').glob('[0-9]*'):
 try:
  if p.stat().st_uid!=1003:continue
  argv=(p/'cmdline').read_bytes().decode().split('\0')
  if not any(a.endswith('/natural_failure_pipeline.py') for a in argv):continue
  planpath=Path(argv[argv.index('--plan')+1]);plan=json.loads(planpath.read_text())
  folder=planpath.parent
  logs=sorted([f for f in folder.rglob('*') if f.is_file()],key=lambda f:f.stat().st_mtime,reverse=True)
  rows.append(dict(pid=int(p.name),task=plan['episodes'][0]['task'],seed=plan['episodes'][0]['seed'],
   age_s=round(time.time()-planpath.stat().st_mtime),
   latest=[dict(file=str(f.relative_to(folder)),age_s=round(time.time()-f.stat().st_mtime),bytes=f.stat().st_size) for f in logs[:2]]))
 except (OSError,ValueError,KeyError):pass
print(json.dumps(dict(time=time.time(),active=len(rows),rows=rows),indent=2))
