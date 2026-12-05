import ast,json,tarfile,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
allowed={'data/review_destination_points.py','data/prepare_collected_successes.py','data/robotwin50_native.py','inference/model_budget.json'}
with tarfile.open(B/'geometry-data-1205.tar.gz') as tf:
 for m in tf:
  assert m.isfile() and m.name in allowed
  data=tf.extractfile(m).read()
  if m.name.endswith('.py'):ast.parse(data)
  else:json.loads(data)
  (B/m.name).write_bytes(data)
print(json.dumps(dict(time=time.time(),files=sorted(allowed),escalation_model='gpt-6.1-sol')))
