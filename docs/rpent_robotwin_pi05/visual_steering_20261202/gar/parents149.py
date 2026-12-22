"""Exercise the actual parent loader on CPU for both recipes, without a Ray launch or an optimizer step."""
from pathlib import Path
import os,sys,subprocess,json,hashlib
H=Path(__file__).resolve().parent
G=H.parent
B=G.parents[2]
if sys.argv[1] not in ('a','b'):
    from gar_priority117 import PY
    for arm in 'ab':
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='3',USE_TF='0',
                 HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONPATH=os.pathsep.join(
                 map(str,[G/f'train149{arm}',B/'training',B/'rlinf',B/'ops'])))
        subprocess.run([PY,'-Bu',__file__,arm],env=env,cwd=B,check=True)
    print('PARENTS149 READY',flush=True)
    sys.exit()
arm=sys.argv[1]
from train142 import prepare
import torch
from unittest.mock import patch
import train142_worker as worker
from gar_worker117 import SizeWorker
from rlinf.models.embodiment.openpi import get_model
from retry_data148 import metadata
assert not torch.cuda.is_available()
torch.set_num_threads(3)
job,cfg=prepare('run')
assert cfg.runner.resume_dir is None
cls=getattr(worker,'One149'+arm)
net=get_model(cfg.actor.model)
with patch.object(SizeWorker,'model_provider_func',return_value=net):
    obj=object.__new__(cls)
    obj.cfg=cfg
    model=obj.model_provider_func()
data=metadata(cfg)
assert model is net and len(data.priority)==20080 and len(data.focus)==16
path=Path(cfg.actor.gar_parent)/'actor/model_state_dict/full_weights.pt'
payload=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
w=payload.get('expert',payload)
state=model.state_dict()
key='gar_mask_proj.weight'
assert (key in w)==(arm=='b')
for k,v in w.items():
    assert torch.equal(state[k],v.to(state[k].dtype)),k
assert (state[key].count_nonzero().item()==0)==(arm=='a')
def indices(n):return [data.index(i)for i in range(32*n)]
starts=indices(12)
shards=[dict(raw=sum(x<13460 for x in starts[r::2]),added=sum(x>=18823 for x in starts[r::2]),
        retry=sum(x>=20068 for x in starts[r::2]))for r in (0,1)]
assert min(s['added']for s in shards)>0
row=dict(arm=arm,step=payload['step'],scope=obj.scope117,matched=len(w),
    marker_nonzero=int(state[key].count_nonzero()),starts=len(data.priority),focused=len(data.focus),probe=shards,
    indices_sha256=hashlib.sha256(json.dumps(starts).encode()).hexdigest())
(H/f'parent149{arm}.json').write_text(json.dumps(row,indent=1))
print('PARENT',row,flush=True)
