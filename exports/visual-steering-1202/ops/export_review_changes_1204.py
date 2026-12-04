"""Export the observed corner-case review results and resulting labels."""
import json,time
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
d=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
rows=[]
for task in ('open_laptop','open_microwave'):
 review=json.loads((d/f'annotation-review-1204/{task}/episode_000000.review.json').read_text())
 label=json.loads((d/f'annotations/{task}/episode_000000.json').read_text())
 rows.append(dict(task=task,review=review,label=label))
out=dict(time=time.time(),examples=rows)
path=b/'results/review-changes-1204.json';path.write_text(json.dumps(out,ensure_ascii=False,indent=2))
print(json.dumps(dict(path=str(path),examples=len(rows))))
