"""Verify a new completed update after the online slot returned the pair."""
import json,time
from pathlib import Path
import torch
torch.set_num_threads(4)
base=Path.home()/'deployment-20261203/bottle-time256-fp32-56'
root=Path.home()/'results/bottle-time256-fp32-56/bottles-stage-grpo/checkpoints'
cp=root/'global_step_2';assert (cp/'dojo-complete.json').exists()
slot=Path('/data/chenyiteng/deployment-20261202/visual-steering56/slot-09-natural-1203')
released=json.loads((slot/'released.json').read_text());complete=json.loads((cp/'dojo-complete.json').read_text())
assert complete['time']>released['time']
weights=torch.load(cp/'actor/model_state_dict/full_weights.pt',map_location='cpu',mmap=True,weights_only=True)
name='paligemma_with_expert.gemma_expert.model.layers.0.self_attn.q_proj.weight'
assert weights[name].dtype==torch.float32 and torch.isfinite(weights[name]).all()
optimizers=[]
for p in sorted((cp/'actor/local_shard_checkpoint').glob('checkpoint_rank_*.pt')):
    state=torch.load(p,map_location='cpu',mmap=True,weights_only=False)['optimizers']['state']
    steps={float(v['step']) for v in state.values()}
    assert 4. in steps and steps<={0.,4.}
    for v in state.values():
        for key in ('exp_avg','exp_avg_sq'):
            assert v[key].dtype==torch.float32 and torch.isfinite(v[key]).all()
    optimizers.append(dict(file=p.name,steps=sorted(steps),fp32_moments_finite=True))
assert len(optimizers)==2 and not torch.cuda.is_initialized()
result=dict(time=time.time(),checkpoint=str(cp),complete=complete,slot_released=released,
            optimizers=optimizers,q_proj_dtype=str(weights[name].dtype),cuda_initialized=False)
(base/'resume-verified.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
