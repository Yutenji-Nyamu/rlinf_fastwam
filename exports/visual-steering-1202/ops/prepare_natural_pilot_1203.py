"""Two real task episodes in the already authorized next-checkpoint online slot."""
import json,shutil
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56');root=b/'slot-09-natural-1203'
root.mkdir(exist_ok=True)
plan=json.loads((b/'collection-queue.json').read_text())
plan['episodes']=[p for p in plan['episodes'] if p['seed']==100000 and p['task'] in ('click_bell','stack_blocks_three')]
assert len(plan['episodes'])==2
plan.update(partial=True,recovery_attempts=1)
(root/'pilot-plan.json').write_text(json.dumps(plan,indent=2))
shutil.copy2(b/'ops/pose_job.py',root/'pose_job.py')
env=json.loads((b/'inference-environment.json').read_text());env['RPENT_VISUAL_STAGE_TOOLS']='1'
(root/'environment.json').write_text(json.dumps(env,indent=2))
command=dict(name='two_real_natural_episodes',
 argv=['/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/bin/python','-uB',
       str(b/'inference/natural_failure_pipeline.py'),'--plan',str(root/'pilot-plan.json')],
 environment=str(root/'environment.json'),cwd=str(b/'rpent'),log='natural-pilot.log',timeout=5400)
(root/'commands.json').write_text(json.dumps([command],indent=2))
print(json.dumps(dict(root=str(root),tasks=[r['task'] for r in plan['episodes']],native_limits=plan['episodes'],
                     partial=True,recovery_candidates_per_failure=1,formal_configuration_changed=False)))
