"""Verify a complete GRPO update after the larger-batch online slot releases 5/6."""
import datetime,json,sys
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
s=b/'slot-08-1203'
root=Path('/home/chenyiteng/results/bottle-time256-56/bottles-stage-grpo/checkpoints')
if not (s/'released.json').is_file():
 print(json.dumps({'complete':False,'waiting_for':'batch slot release'}));raise SystemExit(0)
released=json.loads((s/'released.json').read_text())
entry=json.loads((s/'ready.json').read_text())
matches=[p for p in root.glob('global_step_*/dojo-complete.json')
 if (lambda v:v['step']>entry['step'] and v['time']>released['time'])(json.loads(p.read_text()))]
if not matches:
 print(json.dumps({'complete':False,'waiting_for_checkpoint_after':entry['step']}));raise SystemExit(0)
p=min(matches,key=lambda p:json.loads(p.read_text())['step']);checkpoint=p.parent
files={str(f.relative_to(checkpoint)):f.stat().st_size for f in checkpoint.rglob('*.pt')}
assert len(files)>=3 and all(v>0 for v in files.values())
sys.path.insert(0,'/data/chenyiteng/deployment-20261008/bc-signal-tau-v1/ops')
from common import same
identity=json.loads((Path.home()/'deployment-20261127/bottle-score56/formal-driver-identity.json').read_text())
assert same(identity)
record=dict(complete=True,physical_gpus=[5,6],resume_checkpoint=entry['step'],
 new_checkpoint=json.loads(p.read_text()),checkpoint_files=files,short_test_release=released,
 driver_identity=identity,observed_at=datetime.datetime.now().astimezone().isoformat())
(b/'results/grpo-return-batch-1203.json').write_text(json.dumps(record,indent=2))
print(json.dumps(record))
