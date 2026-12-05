import json,tarfile,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');R=B/'results'
names=['current-delivery-1205.json','lazy-curobo-probe-1205.json','lazy-concurrency-transition-1205.json',
 'capture-rgb-reuse-1205.json','capture-rgb-enabled-1205.json','capture-type-requeue-1205.json','static-api-targets-applied-1205.json',
 'shake-targets-all100-1205.json','geometry-data-deployed-1205.json','scene-points-deployed-1205.json','target-error-finisher-1205.json']
present=[n for n in names if (R/n).is_file()]
with tarfile.open(R/'light-delivery-1205.tar.gz','w:gz') as archive:
 for n in present:archive.add(R/n,arcname=n)
print(json.dumps(dict(files=present,bytes=(R/'light-delivery-1205.tar.gz').stat().st_size,time=time.time())))
