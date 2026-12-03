"""Prepare the existing bounded online slot with concrete benchmark/behavior jobs."""
import json, os, subprocess, sys
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
t=b/'training'; r=b/'slot-05-1203'; r.mkdir(exist_ok=True)
py='/home/chenyiteng/venvs/rlinf-7d07-openpi-robotwin/bin/python'
runtime=b/'rlinf'
(runtime/'rlinf/workers/sft/visual_sft_benchmark_worker.py').write_bytes((t/'visual_sft_benchmark_worker.py').read_bytes())
p=t/'launch_sft.sh'; p.write_text(p.read_text().replace('\r\n','\n'))
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH=str(runtime),JAX_PLATFORMS='cpu',XLA_PYTHON_CLIENT_PREALLOCATE='false')
probe='''from hydra import compose, initialize_config_dir
from rlinf.utils.runner_utils import check_progress
from rlinf.workers.sft.visual_sft_benchmark_worker import VisualSftBenchmarkWorker
with initialize_config_dir(version_base="1.1", config_dir="'''+str(t/'config')+'''"):
 cfg=compose(config_name="sidney_visual_benchmark")
assert cfg.runner.max_steps==4 and cfg.actor.global_batch_size==16
assert all(check_progress(s,4,-1,-1,1.0)[1] is False for s in range(1,5))
print("benchmark imports/compose/no-save: OK")
'''
subprocess.run([py,'-B','-c',probe],env=env,check=True)
spec=[]
for micro in [1,2,4]:
 e=json.loads((b/'sft-environment.json').read_text())
 e.update(SFT_MICROBATCH=str(micro),SFT_RECEIPT_DIR=str(t/f'runs/benchmark1203-micro{micro}'))
 ep=r/f'micro{micro}-environment.json';ep.write_text(json.dumps(e,indent=2))
 spec.append(dict(name=f'sft-micro{micro}',argv=['bash',str(t/'launch_sft.sh'),'sidney_visual_benchmark',f'VisualSteeringSftBenchmarkMicro{micro}'],environment=str(ep),cwd=str(runtime),log=f'micro{micro}.log',timeout=1250))
(r/'pose_job.py').write_bytes((b/'ops/pose_job.py').read_bytes())
(r/'commands.json').write_text(json.dumps(spec,indent=2))
print(json.dumps({'root':str(r),'commands':spec}))
