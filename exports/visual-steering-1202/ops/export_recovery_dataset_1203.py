"""Export a genuinely successful teacher continuation and read it with OpenPI."""
import json, os, subprocess
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
run=b/'results/recovery-1203-02'
receipt=json.loads((run/'receipt.json').read_text())
assert receipt['successful_teacher_candidate'] is True
root=Path('/data2/chenyiteng/visual-steering-20261203/recovery-1203-02')
root.mkdir(exist_ok=True)
assert not (root/'export-launch.json').exists()
py='/home/chenyiteng/venvs/rlinf-7d07-openpi-robotwin/bin/python'
config=b/'training/config/sidney_recovery_loader.yaml'
config.write_text('defaults:\n  - sidney_visual_acceptance\n  - _self_\ndata:\n  train_data_paths: '+str(root/'lerobot')+'\n')
commands=[
 [py,'-uB',str(b/'data/export_recovery_example.py'),'--records-root',str(run/'native_steps'),
  '--output-dir',str(root/'export'),'--teacher-only'],
 [py,'-uB',str(b/'data/recovery_to_lerobot.py'),'--source-export',str(root/'export'),
  '--canonical-template','/data/chenyiteng/datasets/robotwin2/canonical/place-a2b-left-aloha-clean50-20261023',
  '--output',str(root/'lerobot')],
 [py,'-uB',str(b/'training/verify_sft.py'),'--config',str(config),'--mode','data',
  '--output',str(b/'results/recovery-loader.json')],
]
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',XLA_PYTHON_CLIENT_PREALLOCATE='false',
         PYTHONPATH=str(b/'rlinf'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1')
worker=root/'export_once.py'
worker.write_text('import json, subprocess\nfrom pathlib import Path\ncommands='+repr(commands)+'\n'
    +'for command in commands:\n subprocess.run(command,check=True)\n'
    +'Path('+repr(str(root/'EXPORT_COMPLETE.json'))+').write_text(json.dumps({"complete":True,"commands":commands},indent=2))\n')
with (root/'export.log').open('x') as log:
    proc=subprocess.Popen([py,'-uB',str(worker)],cwd=b,env=env,stdin=subprocess.DEVNULL,
                          stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
record=dict(pid=proc.pid,commands=commands,root=str(root))
(root/'export-launch.json').write_text(json.dumps(record,indent=2));print(json.dumps(record))
