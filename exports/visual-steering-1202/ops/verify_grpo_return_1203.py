"""Record the first complete GRPO update after the final online acceptance slot."""
import datetime,json,sys
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
root=Path('/home/chenyiteng/results/bottle-time256-56/bottles-stage-grpo/checkpoints')
checkpoint=root/'global_step_125';p=checkpoint/'dojo-complete.json'
if not p.is_file():
 print(json.dumps({'complete':False,'waiting_for':str(p)}));raise SystemExit(0)
marker=json.loads(p.read_text());released=json.loads((b/'slot-07-1203/released.json').read_text())
assert marker['step']==125 and marker['time']>released['time']
files={str(f.relative_to(checkpoint)):f.stat().st_size for f in checkpoint.rglob('*.pt')}
assert len(files)>=3 and all(size>0 for size in files.values())
sys.path.insert(0,'/data/chenyiteng/deployment-20261008/bc-signal-tau-v1/ops')
from common import same
identity=json.loads((Path.home()/'deployment-20261127/bottle-score56/formal-driver-identity.json').read_text())
assert same(identity)
record={'complete':True,'physical_gpus':[5,6],'resume_checkpoint':124,'new_checkpoint':marker,
 'checkpoint_files':files,'short_test_release':released,'driver_identity':identity,
 'observed_at':datetime.datetime.now().astimezone().isoformat()}
(b/'results/grpo-return-1203.json').write_text(json.dumps(record,indent=2));print(json.dumps(record))
