import ast,hashlib,json,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
probe=json.loads((B/'results/capture-rgb-reuse-1205.json').read_text())
assert probe['passed'] and probe['state_action_max_error']==0 and max(probe['image_mae_max'].values())==0
p=B/'rpent/robots/robotwin/rlinf_env.py';s=p.read_text()
old='environ.get("RPENT_REUSE_CAPTURE_RGB", "0")';new='environ.get("RPENT_REUSE_CAPTURE_RGB", "1")'
assert s.count(old)==1 or s.count(new)==1
s=s.replace(old,new);ast.parse(s);p.write_text(s)
receipt=dict(time=time.time(),enabled_for_new_environments=True,explicit_zero_disables=True,
 sha256=hashlib.sha256(p.read_bytes()).hexdigest(),probe=probe)
(B/'results/capture-rgb-enabled-1205.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))
