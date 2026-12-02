import json,sys
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56');s=b/'slot-02';s.mkdir(exist_ok=True)
assert not (s/'queued.json').exists()
(s/'pose_job.py').write_bytes((b/'slot-01/pose_job.py').read_bytes())
commands=[json.loads((b/'ops/sft-command.json').read_text())]
assert json.loads((b/'results/codex-probe.json').read_text())['ok']
argv=json.loads((b/'inference/agent_smoke_argv.json').read_text())
commands.append(dict(name='codex-guidance-one-call',argv=argv,environment=str(b/'inference-environment.json'),cwd=str(b/'rpent'),log='agent.log',timeout=1200))
(s/'commands.json').write_text(json.dumps(commands,indent=2))
source=(b/'ops/prepare_slot.py').read_text().replace("'slot-01'","'slot-02'")
scope={'__name__':'__main__','__file__':str(b/'ops/prepare_slot.py')}
exec(compile(source,str(b/'ops/prepare_slot.py'),'exec'),scope)
