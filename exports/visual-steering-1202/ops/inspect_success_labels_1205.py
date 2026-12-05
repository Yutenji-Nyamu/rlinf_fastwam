import json
from pathlib import Path
O=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50/natural-success-examples-1205')
for p in sorted((O/'target-review-1205').glob('*/episode_000000.json')):
 r=json.loads(p.read_text());label=json.loads((O/'annotations'/p.parent.name/p.name).read_text())
 print(json.dumps(dict(task=p.parent.name,status=r['status'],attempt=r.get('attempt'),render_review=r.get('render_review'),pending=label.get('target_review_pending'),error=r.get('error'),response=r.get('response')),ensure_ascii=False))
print((O/'prepare.log').read_text()[-1500:])
