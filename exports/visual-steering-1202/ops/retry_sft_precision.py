"""Retry the repaired online SFT at the same saved checkpoint after the agent test."""
import json,os,sys,time,traceback
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56');r=b/'slot-04';r.mkdir(exist_ok=True)
sys.path.insert(0,'/data/chenyiteng/deployment-20261008/bc-signal-tau-v1/ops')
from common import same
try:
 deadline=time.monotonic()+1500
 owner=Path.home()/'deployment-20261127/bottle-score56'
 while time.monotonic()<deadline:
  if (b/'slot-03/released.json').exists() and (owner/'formal-driver-identity.json').exists():
   ident=json.loads((owner/'formal-driver-identity.json').read_text())
   if same(ident):
    cmd=Path('/proc',str(ident['pid']),'cmdline').read_bytes().split(b'\0')
    if any(x.endswith(b'/training_entry.py') for x in cmd) and b'formal' in cmd:break
  time.sleep(1)
 else:raise TimeoutError('Current online check has not returned to its formal owner')
 (r/'pose_job.py').write_bytes((b/'slot-03/pose_job.py').read_bytes())
 (r/'commands.json').write_text(json.dumps([json.loads((b/'ops/sft-command.json').read_text())],indent=2))
 prior=Path.home()/'deployment-20261201/dojo-pose-sync56/slot.py'
 source=prior.read_text().replace('previous = queue.read(PRELUDE / "ready.json")["step"]','previous = 2')
 # This is a repair retry at the checkpoint just saved for the online slot.
 # The accepted dispatch still verifies the live driver identity and full save.
 old='step = max(queue.latest(), previous) + 1';assert source.count(old)==1
 source=source.replace(old,'step = max(queue.latest(), previous)')
 scope={'__name__':'visual_retry','__file__':str(prior)};exec(compile(source,str(prior),'exec'),scope)
 formal=Path(json.loads((owner/'plan.json').read_text())['training_source']).parent
 scope.update(ROOT=r,FORMAL=formal)
 result=scope['arm']();print(json.dumps(result),flush=True)
 (r/'repair-arm.json').write_text(json.dumps(result))
except BaseException:
 (r/'repair-error.txt').write_text(traceback.format_exc());raise
