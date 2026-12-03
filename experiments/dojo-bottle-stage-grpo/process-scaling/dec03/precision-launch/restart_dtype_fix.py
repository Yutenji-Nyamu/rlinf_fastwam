"""Restart only the current fresh precision run, through its existing owner."""
import json,os,signal,sys,subprocess,time
from pathlib import Path
base=Path.home()/'deployment-20261203/bottle-time256-fp32-56'
owner=Path.home()/'deployment-20261127/bottle-score56'
sys.path.insert(0,'/data/chenyiteng/deployment-20261008/bc-signal-tau-v1/ops')
from common import read,same,exact_signal
assert read(owner/'plan.json')['training_source']==str(base/'source')
who=read(owner/'formal-driver-identity.json');assert same(who) and who['uid']==os.getuid()
argv=Path('/proc',str(who['pid']),'cmdline').read_bytes().split(b'\0')
assert os.fsencode(base/'source/tools/dojo_grpo/training_entry.py') in argv and b'formal' in argv
subprocess.run([sys.executable,'-B',str(base/'ops/install_precision.py'),str(base/'source')],check=True)
record=dict(time=time.time(),driver=who,reason='Preserve original Gemma BF16 activation cast with FP32 sharded master parameters',
            first_failure='mat1 float != mat2 BFloat16 at q_proj',hyperparameters_changed=False)
(base/'activation-dtype-fix.json').write_text(json.dumps(record,indent=2))
exact_signal(who,signal.SIGTERM)
print(json.dumps(record))
