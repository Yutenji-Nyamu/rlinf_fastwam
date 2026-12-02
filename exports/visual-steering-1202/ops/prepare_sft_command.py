import json,os
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',XLA_PYTHON_CLIENT_PREALLOCATE='false',PYTHONPATH=str(b/'rlinf'),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1',USE_TF='0',TOKENIZERS_PARALLELISM='false')
env={k:v for k,v in env.items() if k in ('PATH','HOME','USER','LOGNAME','CUDA_VISIBLE_DEVICES','JAX_PLATFORMS','XLA_PYTHON_CLIENT_PREALLOCATE','PYTHONPATH','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','HF_HUB_OFFLINE','USE_TF','TOKENIZERS_PARALLELISM')}
(b/'sft-environment.json').write_text(json.dumps(env,indent=2))
item={'name':'sft-two-real-updates','argv':['bash',str(b/'training/launch_sft.sh'),'sidney_visual_acceptance'],'environment':str(b/'sft-environment.json'),'cwd':str(b/'rlinf'),'log':'sft.log','timeout':1920}
(b/'ops/sft-command.json').write_text(json.dumps(item,indent=2))
print(json.dumps(item))
