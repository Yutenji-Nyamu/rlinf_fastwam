"""Read the existing run's final delivery snapshot without altering its queue."""
import datetime,json,subprocess,sys
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
root=Path('/home/chenyiteng/results/bottle-time256-56/bottles-stage-grpo/checkpoints')
p=max(root.glob('global_step_*/dojo-complete.json'),key=lambda p:json.loads(p.read_text())['step'])
sys.path.insert(0,'/data/chenyiteng/deployment-20261008/bc-signal-tau-v1/ops')
from common import same
identity=json.loads((Path.home()/'deployment-20261127/bottle-score56/formal-driver-identity.json').read_text())
run=Path.home()/'deployment-20261201/bottle-time256-56'
out=dict(time=datetime.datetime.now().astimezone().isoformat(),latest_checkpoint=json.loads(p.read_text()),
 checkpoint_files={str(f.relative_to(p.parent)):f.stat().st_size for f in p.parent.rglob('*.pt')},
 driver_alive=same(identity),
 progress={str(g):json.loads((run/f'native-g{g}/progress.json').read_text()) for g in [5,6]},
 disks=subprocess.check_output(['df','-h','/home/chenyiteng','/data','/data2'],text=True),
 memory=subprocess.check_output(['free','-h'],text=True),
 gpu=subprocess.check_output(['nvidia-smi','-i','4,5,6,7','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader'],text=True))
print(json.dumps(out))
