import hashlib,json,os,sys,time
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
o=Path.home()/'deployment-20261128/fastwam-expo56'
sys.path.insert(0,'/data/chenyiteng/deployment-20261008/bc-signal-tau-v1/ops')
from common import same
assert json.loads((o/'status.json').read_text())['phase']=='WAIT_DOJO_56'
assert same(json.loads((o/'identity.json').read_text()))
p=b/'formal-queue.json';plan=json.loads(p.read_text())
assert plan['configs'] in (['sidney_language','sidney_visual'],['sidney_visual'])
before=dict(plan);plan.update(configs=['sidney_visual'],updated=time.time(),reason='user requested one visual+language SFT; language-only run cancelled')
t=p.with_suffix('.next');t.write_text(json.dumps(plan,indent=2));os.replace(t,p)
record={'time':time.time(),'before_configs':before['configs'],'configs':plan['configs'],'formal_started':False,'physical_gpus':[5,6],'sequence':['GRPO target 300','visual+language SFT','existing EXPO','existing RLT']}
(b/'results/single-sft-queue-1203.json').write_text(json.dumps(record,indent=2));print(json.dumps(record))
