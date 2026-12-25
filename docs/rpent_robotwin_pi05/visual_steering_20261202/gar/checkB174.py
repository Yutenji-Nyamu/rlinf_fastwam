from build174 import B,M,G,T,W,read,write
import os,sys,subprocess
from pathlib import Path
if len(sys.argv)==1:
    cmd=[sys.executable,'-Bu',__file__,'test']
    parts=[G/'eval174ext',G/'native141',B/'ops',B/'inference',B/'training',B/'rlinf',B/'rlinf/docs/rpent_robotwin_pi05/visual_steering_20261202/gar',B/'rpent']
    env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,parts)),CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',OMP_NUM_THREADS='3',MKL_NUM_THREADS='3',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',USE_TF='0',GAR_BUDGET='4')
    from size_runtime import setting
    cmd[0]=setting('--pi05-python')
    env.update(read(B/'inference-environment.json'))
    env.update(CUDA_VISIBLE_DEVICES='',PYTHONPATH=os.pathsep.join(map(str,parts)))
    sys.exit(subprocess.call(cmd,cwd=B/'rpent',env=env))
from response174 import cases
from collections import Counter
import numpy as np
counts=Counter()
for name,ref,k,arm,rgb,q,paths in cases():
    assert 0<=k<min(map(len,paths.values()))
    counts[ref['stage']]+=1
print('counts',counts,flush=True)
assert sum(counts.values())==163
import gar_policy119 as policy,resident141
from eval142_policy import adapt
from bind174 import install_horizon
adapt(resident141)
install_horizon(policy,resident141)
y,known,meta=policy.unpack([dict(task='put_object_cabinet',gar=dict(available=1,budget=4,phase='plan',goals=[dict(role='lift',slot=100,offset=0,values=[.5]*6)]))])
assert y.shape==(1,100,14) and known[0,99,:6].all()
from robots.robotwin import pi05
from unittest.mock import patch
import torch
import rlinf.models.embodiment.openpi as opi
from omegaconf import OmegaConf
meta=pi05.runtime_contract()
assert (meta['use_length'],meta['num_steps'])==(100,1)
class Warm:
    def to(self,device):return self
    def eval(self):return self
    def predict_action_batch(self,data,**kwargs):assert len(data['states'])==1
def fake_model(cfg):
    assert cfg.num_action_chunks==cfg.openpi.action_horizon==cfg.openpi.action_chunk==100
    return Warm()
import contextlib
base=OmegaConf.load(B/'training/config/sidney_sft_base.yaml').actor.model.model_path
facade=pi05.Pi05VLAFacade
called=[]
with patch.object(opi,'get_model',fake_model),patch.object(torch.random,'fork_rng',return_value=contextlib.nullcontext()),patch.object(facade.__bases__[0],'__init__',lambda self: called.append(1)):
    facade(Path(base),B/'rlinf',143)
assert called==[1]
print('policy pass',flush=True)
from response174 import run
import response174
old=cases
def small():
    for a in old():
        if a[0].startswith('340-carry-'):yield a
response174.cases=small
import inspect
code=inspect.getsource(run).replace('assert len(report)==163','assert len(report)==2')
exec(compile(code,'smoke_response','exec'),vars(response174))
response174.run(Path(read(G/'finished.json')['raw']).parents[2]/'gar170-one/checkpoints/global_step_100000',W/'smoke-follow.json')
write(W/'testB.json',dict(stages=counts,horizon=100,mask=int(known.sum()),forward=2))
