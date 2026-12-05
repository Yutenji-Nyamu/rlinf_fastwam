import json,os,signal,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
rows=[json.loads(p.read_text()) for p in (D/'target-review-1205').glob('*/episode_*.json') if p.name.count('.')==1]
assert len(rows)==150 and all(r['status']=='reviewed' for r in rows)
p=Path('/proc/2247393');cmd=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode()
assert p.stat().st_uid==1003 and str(B/'ops/start_target_queue_1205.py') in cmd
os.kill(2247393,signal.SIGCONT)
receipt=dict(time=time.time(),pid=2247393,state='resumed',gallery_reviewed=150,
 decision='Continue full review with measured TCP; static API pilot verified, new captures preserve actor points; VLM surface fallback remains for old data without poses')
(B/'results/target-full-hold-1205.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))
