"""Merge five existing real episodes and verify reindexing through the native loader."""
import json,os,subprocess,sys
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
d=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
sys.path.insert(0,str(b/'data'))
from merge_joint_roots import merge
out=d/'sample-joint-merge-check'
fixture=b/'results/merge-check-input.json'
fixture.write_text(json.dumps(dict(complete=True,fixture='five_actual_expert_samples_for_merge_test')))
result=merge(d/'sample-joint-points-v1',d/'sample-joint-operation-v1',out,fixture,sample=True)
assert result['episodes']==5 and result['frames']==881 and len(result['tasks'])==5
config=b/'training/config/sidney_merge_loader.yaml'
config.write_text('defaults:\n  - sidney_visual_acceptance\n  - _self_\ndata:\n  train_data_paths: '+str(out)+'\n')
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',XLA_PYTHON_CLIENT_PREALLOCATE='false',
         PYTHONPATH=str(b/'rlinf'),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1')
receipt=b/'results/joint-merge-loader.json'
subprocess.run([sys.executable,'-uB',str(b/'training/verify_sft.py'),'--config',str(config),'--mode','data',
                '--output',str(receipt)],env=env,cwd=b,check=True)
result['loader']=json.loads(receipt.read_text())
(b/'results/joint-merge-check.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
