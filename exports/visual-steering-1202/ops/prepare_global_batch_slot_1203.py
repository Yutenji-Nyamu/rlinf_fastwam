"""Prepare the next accepted 5/6 slot for a bounded global-batch sweep."""
import json,os,shutil,subprocess,tarfile
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
slot=b/'slot-08-1203'
assert (b/'slot-07-1203/released.json').is_file()
with tarfile.open(b/'global-batch-increment.tar') as archive:
 for item in archive:
  target=b/item.name
  assert item.isfile() and target.resolve().is_relative_to(b.resolve())
  target.write_bytes(archive.extractfile(item).read())
shutil.copyfile(b/'training/visual_sft_benchmark_worker.py',b/'rlinf/rlinf/workers/sft/visual_sft_benchmark_worker.py')
py='/home/chenyiteng/venvs/rlinf-7d07-openpi-robotwin/bin/python'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH=str(b/'rlinf'),JAX_PLATFORMS='cpu',OMP_NUM_THREADS='1')
code='''from hydra import compose,initialize_config_dir
from rlinf.workers.sft.visual_sft_benchmark_worker import VisualSftBenchmarkWorker
from rlinf.utils.runner_utils import check_progress
with initialize_config_dir(version_base='1.1',config_dir='/data/chenyiteng/deployment-20261202/visual-steering56/training/config'):
 for batch in [16,32,64,128]:
  cfg=compose(config_name='sidney_visual_benchmark',overrides=[f'actor.global_batch_size={batch}',f'actor.micro_batch_size={batch//2}'])
  assert cfg.actor.global_batch_size==batch and cfg.actor.micro_batch_size==batch//2
  assert cfg.runner.max_steps==4 and cfg.runner.save_interval==-1
  assert str(cfg.cluster.component_placement.actor.placement)=='5,6'
  assert all(not check_progress(s,4,-1,-1,1.0)[1] for s in range(1,5))
print('batch16/32/64/128 compose and no-save OK')
'''
check=subprocess.run([py,'-B','-c',code],cwd=b/'rlinf',env=env,text=True,capture_output=True)
print(check.stdout,check.stderr,flush=True);check.check_returncode()
slot.mkdir(exist_ok=True)
assert not (slot/'queued.json').exists()
shutil.copyfile(b/'ops/pose_job.py',slot/'pose_job.py')
(slot/'sft-environment.json').write_bytes((b/'sft-environment.json').read_bytes())
spec=[dict(name='global-batch16-32-64-optional128',argv=[py,'-uB',str(b/'training/benchmark_batch_sweep.py')],
 environment=str(slot/'sft-environment.json'),cwd=str(b/'rlinf'),log='batch-sweep.log',timeout=5100)]
(slot/'commands.json').write_text(json.dumps(spec,indent=2))
print(json.dumps(dict(slot=str(slot),commands=spec,cpu_prepare_passed=True)))
