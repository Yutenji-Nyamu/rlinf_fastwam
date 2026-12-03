"""Check actual OpenPI grouping and values before the fresh GRPO launch (CPU)."""
import collections
import json
import os
from pathlib import Path
import sys
import torch
from omegaconf import OmegaConf

base=Path(sys.argv[1]);sys.path.insert(0,str(base/'source'))
torch.set_num_threads(4)
from rlinf.models.embodiment.openpi import get_model
from rlinf.hybrid_engines.fsdp.utils import get_fsdp_wrap_policy
from rlinf.hybrid_engines.fsdp.fp32_master_policy import fp32_master_native_policy
cfg=OmegaConf.load(base/'config/formal.yaml')
model=get_model(cfg.actor.model)
original={k:(p.dtype,p.requires_grad) for k,p in model.named_parameters()}
policy=get_fsdp_wrap_policy(model,cfg.actor.fsdp_config,False,cfg.actor.model.model_type)
_,root_mp=fp32_master_native_policy(model,policy)
for k,p in model.named_parameters():
    dtype,trainable=original[k]
    assert p.dtype==(torch.float32 if trainable else dtype),(k,dtype,p.dtype)
summary=collections.Counter()
for row in model._fp32_master_precision_audit:
    summary[f"{row['compute']}/trainable={row['trainable']}"]+=row['numel']
probe_name='paligemma_with_expert.gemma_expert.model.layers.0.self_attn.q_proj.weight'
probe=dict(model.named_parameters())[probe_name].detach().flatten()[:100000].clone()
# Same supplied gradient, old in-place BF16 vs FP32 masters; this isolates rounding.
low=torch.nn.Parameter(probe.bfloat16());master=torch.nn.Parameter(probe.float().clone())
args=dict(lr=cfg.actor.optim.lr,betas=(.9,.95),eps=1e-8,weight_decay=.01)
lo=torch.optim.AdamW([low],**args);hi=torch.optim.AdamW([master],**args)
for _ in range(10):
    low.grad=torch.ones_like(low);master.grad=torch.ones_like(master)
    lo.step();hi.step()
receipt=dict(original_model=cfg.actor.model.model_path,
             trainable_storage='torch.float32',compute_groups=dict(summary),
             wrap_units=len(model._fp32_master_precision_audit),
             native_compute_preserved=True, frozen_storage_preserved=True,
             scalar_probe=dict(numel=probe.numel(),steps=10,
                 bf16_changed=int((low.detach().float()!=probe).sum()),
                 fp32_changed=int((master.detach()!=probe).sum()),
                 fp32_adam_state=str(hi.state[master]['exp_avg'].dtype)),
             cuda_initialized=torch.cuda.is_initialized())
assert not receipt['cuda_initialized']
assert receipt['scalar_probe']['fp32_changed'] == probe.numel()
(base/'cpu-precision.json').write_text(json.dumps(receipt,indent=2))
(base/'precision-units.json').write_text(json.dumps(model._fp32_master_precision_audit,indent=2))
if (base/'prepared.json').exists():
    prepared=json.loads((base/'prepared.json').read_text())
    prepared['precision_check']=receipt
    (base/'prepared.json').write_text(json.dumps(prepared,indent=2))
print(json.dumps(receipt))
