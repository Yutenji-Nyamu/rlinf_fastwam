import json,os,subprocess,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
p=D/'quality-review-extra-1204.json';rows=json.loads(p.read_text())
for r in rows:r.setdefault('recheck_after',time.time())
p.write_text(json.dumps(rows,indent=2))
with (D/'quality-finisher-1204.log').open('a') as log:
    job=subprocess.Popen(['/usr/bin/python3','-uB',str(B/'ops/finish_quality_review_1204.py')],
        env={**os.environ,'CUDA_VISIBLE_DEVICES':''},cwd=B,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
row=dict(time=time.time(),pid=job.pid,priority_corner_cases=rows)
(D/'quality-finisher-1204-launch.json').write_text(json.dumps(row,indent=2));print(json.dumps(row))
