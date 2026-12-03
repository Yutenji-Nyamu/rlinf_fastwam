"""Append one bounded behavior replay to the already prepared short slot."""
import json
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56');slot=b/'slot-05-1203'
spec=json.loads((slot/'commands.json').read_text())
assert len(spec)==3 and all(x['name'].startswith('sft-micro') for x in spec)
py='/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/bin/python'
out=b/'results/behavior-1203-01'
argv=[py,'-uB',str(b/'inference/behavior_recovery_smoke.py'),
 '--vla-backend','pi05','--pi05-python','/data/chenyiteng/deployment-20261015/rpent-pi05-g4/pi05-runtime/bin/python',
 '--pi05-rlinf-repo','/data/chenyiteng/projects/rlinf-shenzhen/worktrees/sidney-pi05-current-rlinf',
 '--vla-model-path','/data/chenyiteng/models/rlinf-native/sidney-pi05-robotwin-e49e2ab',
 '--robotwin-assets-path','/data/chenyiteng/projects/rlinf-shenzhen/RoboTwin-RLinf-support',
 '--task-name','place_a2b_left','--task-config','demo_clean','--seed','100000',
 '--cuda-device','5','--max-policy-chunks','8','--output-dir',str(out),
 '--request-json',str(b/'inference/replay_guidance_request.json')]
spec.append(dict(name='guided-behavior-eight-h50',argv=argv,environment=str(b/'inference-environment.json'),cwd=str(b/'rpent'),log='behavior.log',timeout=1200))
(slot/'commands.json').write_text(json.dumps(spec,indent=2))
print(json.dumps(spec[-1]))
