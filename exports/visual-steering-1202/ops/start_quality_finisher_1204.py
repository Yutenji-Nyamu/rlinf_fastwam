import json,os,subprocess,time
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
d=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
launch=d/'quality-finisher-1204-launch.json'
if launch.exists():
 old=json.loads(launch.read_text());p=Path(f'/proc/{old["pid"]}/cmdline')
 if p.exists() and b'finish_quality_review_1204.py' in p.read_bytes():
  print(json.dumps(old));raise SystemExit(0)
with (d/'quality-finisher-1204.log').open('a') as log:
 p=subprocess.Popen(['/usr/bin/python3','-uB',str(b/'ops/finish_quality_review_1204.py')],
      env={**os.environ,'CUDA_VISIBLE_DEVICES':''},cwd=b,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
row=dict(time=time.time(),pid=p.pid)
launch.write_text(json.dumps(row,indent=2));print(json.dumps(row))
