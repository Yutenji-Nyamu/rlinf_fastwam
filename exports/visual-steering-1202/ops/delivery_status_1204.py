"""Read current project progress for the user-facing handoff; no mutation to jobs."""
import json,os,time,subprocess
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
d=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
new=Path.home()/'deployment-20261203/bottle-time256-fp32-56'
owner=Path.home()/'deployment-20261127/bottle-score56'
def read(p):return json.loads(p.read_text()) if p.exists() else None
labels={p.name:len(list(p.glob('episode_*.json'))) for p in (d/'annotations').iterdir() if p.is_dir()}
checkpoints=[]
for p in sorted((Path.home()/'results/bottle-time256-fp32-56/bottles-stage-grpo/checkpoints').glob('global_step_*/dojo-complete.json')):
    files=[p.parent/'actor/model_state_dict/full_weights.pt',*sorted((p.parent/'actor/local_shard_checkpoint').glob('checkpoint_rank_*.pt'))]
    checkpoints.append(dict(complete=read(p),files={str(f.relative_to(p.parent)):f.stat().st_size for f in files},
                            files_complete=len(files)==3 and all(f.stat().st_size>0 for f in files)))
out=dict(time=time.time(),labels=dict(completed=sum(labels.values()),expected=2500,tasks_covered=len(labels),per_task=labels),
         owner_status=read(owner/'status.json'),grpo_status=read(new/'status.json'),checkpoints=checkpoints,
         first_update_verified=read(new/'first-update-verified.json'),
         pilot={n:read(b/'slot-09-natural-1203'/n) for n in ['ready.json','started.json','result.json','released.json']},
         natural_cases=[read(p) for p in (d/'natural-rollouts').glob('*/seed-*/done.json')],
         queue=read(b/'collection-queue.json'),sft_queue=read(b/'formal-queue.json'),
         gpu56=subprocess.check_output(['nvidia-smi','-i','5,6','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader'],text=True),
         free_gib={str(p):os.statvfs(p).f_bavail*os.statvfs(p).f_frsize/2**30 for p in [Path.home(),Path('/data'),Path('/data2')]})
(b/'results/delivery-status-1204.json').write_text(json.dumps(out,indent=2))
print(json.dumps({k:v for k,v in out.items() if k not in ['queue','first_update_verified']}))
