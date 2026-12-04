import json,os
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
d=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
out={'sources':{},'processes':[]}
for name in ('beat_block_hammer','dump_bin_bigbin','shake_bottle_horizontally'):
 out['sources'][name]=(b/f'robotwin-source-cache/envs/{name}.py').read_text()
for p in Path('/proc').glob('[0-9]*'):
 try:
  if p.stat().st_uid!=os.getuid():continue
  cmd=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
  if any(x in cmd for x in ('parallel_natural_collection.py','finish_missing_labels_1204.py','robotwin50_annotate.py')):
   stat=(p/'stat').read_text().rsplit(')',1)[1].split()
   out['processes'].append(dict(pid=int(p.name),ppid=int(stat[1]),pgid=int(stat[2]),sid=int(stat[3]),cmd=cmd))
 except (FileNotFoundError,PermissionError,ProcessLookupError):pass
out['queue']=json.loads((b/'collection-queue.json').read_text())
out['queue'].pop('episodes')
out['last_request']=json.loads((d/'requests/shake_bottle_horizontally/episode_000048.json').read_text())
out['last_responses']=[]
for p in sorted((d/'responses/shake_bottle_horizontally').glob('*000048*'),key=lambda p:p.stat().st_mtime,reverse=True)[:4]:
 if p.is_file():out['last_responses'].append(dict(path=str(p),text=p.read_text(errors='replace')[-10000:]))
out['reuse_job']=(Path.home()/'deployment-20261130/dojo-kit-reuse56/reuse_job.py').read_text()
print(json.dumps(out,ensure_ascii=False))
