"""Build current point-only samples and verify original loader, on CPU."""
import json,os,subprocess,tarfile
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
d=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
py='/home/chenyiteng/venvs/rlinf-7d07-openpi-robotwin/bin/python'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',XLA_PYTHON_CLIENT_PREALLOCATE='false',
 PYTHONPATH=str(b/'rlinf'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1')
out=d/'sample-joint-points-v1';read=b/'results/points-reading-1203'
commands=[
 [py,'-uB',str(b/'data/robotwin50_pipeline.py'),'build','--manifest',str(d/'source_manifest.json'),
  '--annotations',str(d/'annotations'),'--tasks','place_a2b_left','stack_blocks_two','--limit-per-task','1','--output',str(out)],
 [py,'-uB',str(b/'data/export_joint_samples.py'),'--dataset',str(out),'--output',str(read)]]
config=b/'training/config/sidney_joint_points_loader.yaml'
config.write_text('defaults:\n  - sidney_visual_acceptance\n  - _self_\ndata:\n  train_data_paths: '+str(out)+'\n')
commands.append([py,'-uB',str(b/'training/verify_sft.py'),'--config',str(config),'--mode','data',
                 '--output',str(read/'joint-points-loader.json')])
for command in commands:
 subprocess.run(command,cwd=b,env=env,check=True)
report=json.loads((d/'annotations/PREPARATION_REPORT.json').read_text())
summary={k:report[k] for k in ['episodes','labeled','requests']}
summary['state_alignment_max_error']=max(x['state_alignment_max_error'] for x in report['receipts'])
summary['tasks']=len({x['task'] for x in report['receipts']})
(read/'preparation-summary.json').write_text(json.dumps(summary,indent=2))
with tarfile.open(b/'results/points-reading-1203.tar','w') as tar:
 for p in read.iterdir():
  if p.is_file() and p.suffix in ['.png','.json']: tar.add(p,arcname=p.name)
print(json.dumps(dict(dataset=str(out),bundle=str(b/'results/points-reading-1203.tar'),preparation=summary)))
