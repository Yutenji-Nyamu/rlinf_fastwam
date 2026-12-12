"""Amortize setup across equal-shape AdamW ablations, in a disposable worker only."""
from contextlib import nullcontext
import copy,json
from pathlib import Path
from types import MethodType
import torch
import torch.distributed as dist
from omegaconf import OmegaConf,open_dict


def measure_grid(worker,probe,measure):
    from size_sort_gate import use_gate
    from upstream.openpi.models_pytorch.gemma_pytorch import PaliGemmaWithExpertModel
    from size_slot2_hotspots import HITS
    rank=worker._rank
    root=Path(probe.output)
    specs=json.loads((Path(probe.shared)/"drawer.json").read_bytes())
    actor=worker.cfg.actor
    original=OmegaConf.to_container(actor,resolve=False)
    tower=worker.model.module.paligemma_with_expert
    native=tower.forward
    opt=copy.deepcopy(worker.optimizer.state_dict())
    sched=copy.deepcopy(worker.lr_scheduler.state_dict())
    # The FSDP worker may preallocate optimizer slots before the first update.
    # Restore that actual initial state including fresh counters and moment buffers.
    if probe.get("checkpoint"):raise ValueError("This grid starts from a fresh AdamW job")
    for name,options in specs.items():
        dst=root/name
        (dst/"scratch").mkdir(exist_ok=True,parents=True)
        worker.optimizer.zero_grad(set_to_none=True)
        worker.optimizer.load_state_dict(copy.deepcopy(opt))
        worker.lr_scheduler.load_state_dict(copy.deepcopy(sched))
        with open_dict(actor):
            for k in ("size_slot2_attention_mode","size_saved_mlp_layers","size_action_loss_only"):
                actor[k]=options.get(k,original.get(k))
        skip=actor.get("size_action_loss_only")
        if skip and not original.get("size_action_loss_only"):
            tower.forward=MethodType(PaliGemmaWithExpertModel.forward,tower)
            tower.size_final_action_queries=0
            tower.size_reuse_residual=bool(actor.get("size_reuse_residual",False))
            tower.size_share_joint_angles=bool(actor.get("size_share_joint_angles",False))
        else:tower.forward=native
        tower.size_action_loss_only=bool(skip)
        # The ordinary probe reloads shared prompt shards and both raw batches on every call.
        p=OmegaConf.create(OmegaConf.to_container(probe,resolve=True))
        p.output=str(dst)
        HITS.clear()
        torch.cuda.empty_cache()
        dist.barrier()
        gate=options.get("size_sort_gate")
        with use_gate(worker,gate) if gate else nullcontext():
            measure(worker,p)
        activation=f"activation-policy-rank-{rank}.json"
        (dst/"scratch"/activation).write_bytes((root/"scratch"/activation).read_bytes())
        (dst/f"hits-{rank}.json").write_text(json.dumps(HITS))
        dist.barrier()
        if rank==0:print("finished drawer B32",name,flush=True)
    return {"rank":rank,"cases":len(specs)}
