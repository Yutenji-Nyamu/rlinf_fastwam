import json,tarfile,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');R=B/'results'
names=['current-delivery-1205.json','lazy-curobo-probe-1205.json','lazy-concurrency-transition-1205.json',
 'capture-rgb-reuse-1205.json','capture-rgb-enabled-1205.json','capture-type-requeue-1205.json','static-api-targets-applied-1205.json',
 'shake-targets-all100-1205.json','geometry-data-deployed-1205.json','scene-points-deployed-1205.json','target-error-finisher-1205.json',
 'task-goal-deploy-1205.json','v4-joint-check-1205.json','v4-joint-loader-1205.json','lift-pot-contact-evidence-1205.json','receiver-stage-evidence-1205.json','target-review-queue-1205.json','recovery-liveness-1205.json']
present=[n for n in names if (R/n).is_file()]
present += [n for n in ['receiver-refinement-check-1205.json','global-collection-transition-1205.json','global-scheduler-check-1205.json','regular-model-budget-1205.json','published-rpent.json'] if (R/n).is_file()]
with tarfile.open(R/'light-delivery-1205.tar.gz','w:gz') as archive:
 for n in present:archive.add(R/n,arcname=n)
 d=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
 for n in ['goal-structure-audit-1205.json','human-visual-feedback-1205.json','second-visual-feedback-1205.json','rule-retry-1205.json']:
  if (d/n).is_file():archive.add(d/n,arcname=n)
print(json.dumps(dict(files=present,bytes=(R/'light-delivery-1205.tar.gz').stat().st_size,time=time.time())))
