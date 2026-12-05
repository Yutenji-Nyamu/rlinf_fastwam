"""Record the live role configuration and actual post-change annotation choices."""
import json,time,sys
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
sys.path.insert(0,str(B/'inference'))
from model_budget import role_config
roles={name:role_config(name) for name in ['annotation','review','point_review','online','failure_selection','recovery','recovery_retry']}
recent=[]
for p in sorted((D/'target-review-1205').glob('*/episode_*.json'),key=lambda p:p.stat().st_mtime,reverse=True):
 if p.name.count('.')!=1:continue
 r=json.loads(p.read_text());recent.append(dict(task=r['task'],episode=r['episode'],model=r.get('model'),status=r['status'],modified=p.stat().st_mtime))
 if len(recent)==8:break
out=dict(time=time.time(),roles=roles,review_workers='current in-memory pass 8; subsequent processes capped at 4',
 subagents='all three completed; no new subagents after user restored regular budget',recent_review=recent)
(B/'results/regular-model-budget-1205.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
