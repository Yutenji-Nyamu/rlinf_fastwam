"""Build actual contact-task episodes, resume without rewriting them, and read via the original loader."""
import json,os,subprocess,time
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
d=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
py='/home/chenyiteng/venvs/rlinf-7d07-openpi-robotwin/bin/python'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',XLA_PYTHON_CLIENT_PREALLOCATE='false',
         PYTHONPATH=str(b/'rlinf'),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1')
out=d/'sample-joint-operation-v1';receipt=b/'results/operation-joint-loader.json'
command=[py,'-uB',str(b/'data/robotwin50_pipeline.py'),'build','--manifest',str(d/'source_manifest.json'),
         '--annotations',str(d/'annotations'),'--tasks','open_laptop','click_bell','place_a2b_right',
         '--limit-per-task','1','--output',str(out),'--resume']
subprocess.run(command,env=env,cwd=b,check=True)
before={str(p):p.stat().st_mtime_ns for p in out.glob('data/*/*.parquet')}
subprocess.run(command,env=env,cwd=b,check=True)
assert before=={str(p):p.stat().st_mtime_ns for p in out.glob('data/*/*.parquet')}
config=b/'training/config/sidney_operation_loader.yaml'
config.write_text('defaults:\n  - sidney_visual_acceptance\n  - _self_\ndata:\n  train_data_paths: '+str(out)+'\n')
subprocess.run([py,'-uB',str(b/'training/verify_sft.py'),'--config',str(config),'--mode','data','--output',str(receipt)],
               env=env,cwd=b,check=True)
result=dict(dataset=str(out),build=json.loads((out/'SAMPLE_COMPLETE.json').read_text()),
            resume_keeps_parquet_mtime=True,loader=json.loads(receipt.read_text()))
(b/'results/operation-joint-check.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
