"""Single-example CPU backward smoke check. Use the same environment as gar_train117.py check."""
import sys
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TORCH_COMPILE_DISABLE"] = os.environ["TORCHDYNAMO_DISABLE"] = "1"
base = Path(sys.argv[1]).resolve()
sys.path[:0] = [str(base / "ops"), str(base / "training"), str(base / "rlinf")]
from gar_train117 import build, read
import torch,numpy as np
from size_pools import build_loader
from gar_worker117 import action_loss, priority_table, bridge116
from rlinf.models.embodiment.openpi import get_model
from torch.utils._pytree import tree_map
from rlinf.utils.pytree import register_pytree_dataclasses
import json
torch.set_num_threads(4)
torch.manual_seed(117)
job,cfg,_=build('raw')
cfg.data.num_workers=0
table=priority_table(read(Path(cfg.data.size_manifest)))
batch=next(iter(build_loader(cfg,2,0)[0]))
obs,a,l,keys=batch
print('loader',tuple(a.shape),l.shape,keys.tolist(),l.tolist(),flush=True)
masks=table[np.array(keys)]<=2
pick=int(masks.sum((1,2)).argmax())
mask=torch.tensor(masks[pick:pick+1])
assert mask.any()
register_pytree_dataclasses(obs)
obs=tree_map(lambda x:x[pick:pick+1] if x is not None else None,obs)
net=get_model(cfg.actor.model).to("cpu").train()
print('grad scope',sum(p.numel() for p in net.parameters() if p.requires_grad),flush=True)
info=dict(frame=int(keys[pick]),known=int(mask.sum()),check={})
for stage in ['raw','guided']:
 if stage=='guided':
    bridge116.install(net)
 net.zero_grad(set_to_none=True)
 loss=action_loss(net,(obs,a[pick:pick+1],l[pick:pick+1],None if stage=='raw' else mask))
 loss.backward()
 g=net.action_out_proj.weight.grad.float().norm().item()
 assert g>0 and np.isfinite(g)
 stats=dict(loss=float(loss.detach()),out_grad=g,trainable=sum(p.numel()for p in net.parameters()if p.requires_grad),vision_grad=any(p.grad is not None for p in net.paligemma_with_expert.paligemma.parameters()))
 if stage=='guided':
    grad=net.gar_mask_proj.weight.grad.float().norm().item()
    assert grad>0 and np.isfinite(grad)
    stats.update(marker_grad=grad)
 info['check'][stage]=stats
 print(stage,stats,flush=True)
print('DATA107='+json.dumps(info))
