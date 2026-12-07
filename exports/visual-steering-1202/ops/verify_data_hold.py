import json,os,sys
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone
import shutil,subprocess,time
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56');sys.path.insert(0,str(b/'ops'))
from pause_data_creation import inspect
from usage_by_role import role_for
d=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
hold=json.loads((b/'DATA_CREATION_PAUSED.json').read_bytes()); t=hold['paused_at']
cfg=json.loads((b/'inference-environment.json').read_bytes())
role=Counter(); last=None
for f in (Path(cfg['CODEX_HOME'])/'sessions').rglob('*.jsonl'):
 if f.stat().st_mtime<=t:continue
 with f.open('rb') as fp:
  head=fp.read(256*1024); k=role_for(head)
  if not k:continue
  fp.seek(max(0,f.stat().st_size-512*1024)); tail=fp.read()
  for line in tail.splitlines():
   if b'token_count' not in line:continue
   try:ev=json.loads(line)
   except ValueError:continue
   if (ev.get('payload') or {}).get('type')!='token_count':continue
   stamp=datetime.fromisoformat(ev['timestamp'].replace('Z','+00:00')).timestamp()
   if stamp>t:role[k]+=1;last=max(last or 0,stamp)
stats=inspect()
labels=Counter(); skipped=Counter()
for f in (d/'collected-random-review-1206').glob('*/finished.json'):
 r=json.loads(f.read_bytes())
 if r.get('status') in ('recovered','natural_success'):labels[r['status']]+=1
stats.update(time=time.time(),local_time=time.strftime('%Y-%m-%d %H:%M:%S %z'),hold_local=time.strftime('%Y-%m-%d %H:%M:%S %z',time.localtime(t)),minutes_since_hold=round((time.time()-t)/60,2),usage_events_after_hold=dict(role),last_after_hold=last,ready_labels=dict(labels),
 gpu_snapshot=subprocess.check_output(['nvidia-smi','-i','5,6','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader'],text=True).strip().splitlines(),
 free_gib={k:round(shutil.disk_usage(k).free/2**30,2) for k in ['/home','/data','/data2']})
(b/'results/data-creation-hold-1207.json').write_text(json.dumps(stats,indent=2))
print(json.dumps(stats))
