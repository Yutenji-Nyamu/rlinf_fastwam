"""Two CPU FSDP ranks compare the real 64-row updates to CSPD's published optimizer."""
import argparse
import ast
from copy import deepcopy
import json
import math
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from size_prompt_optim import ShardedPromptMuon, cspd_scheduler


def author_reference(path):
    source = ast.parse(path.read_text())
    names = {"Muon", "newton_schulz5", "make_optimizer", "cosine_lr"}
    source.body = [d for d in source.body if getattr(d, "name", None) in names]
    assert {d.name for d in source.body} == names
    ns = dict(torch=torch, dist=dist, math=math)
    exec(compile(source, str(path), "exec"), ns)
    return ns


class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.frozen = torch.nn.Parameter(torch.zeros(4096), requires_grad=False)
        self.vision = torch.nn.Parameter(torch.randn(64, 2048) * .02)
        self.action = torch.nn.Parameter(torch.randn(64, 1024) * .02)

    def forward(self, weights):
        return (self.vision * weights[0]).sum() + (self.action * weights[1]).sum()


def compare(name, reference):
    torch.manual_seed(1037)
    model = TinyPolicy()
    base = [torch.nn.Parameter(p.detach().clone()) for p in (model.vision, model.action)]
    net = FSDP(model, device_id=torch.device("cpu"), use_orig_params=True)
    pair = [net.module.vision, net.module.action]
    peak = .03 if name == "muon" else .01
    expected = [reference["make_optimizer"](name, p) for p in base]

    def optimizer():
        if name == "muon":
            return ShardedPromptMuon(*pair, 64, peak, net.process_group)
        return torch.optim.AdamW(pair, lr=peak, betas=(.9, .999), weight_decay=0)

    opt = optimizer()
    schedule = cspd_scheduler(opt, 40000, .1)
    errors = []
    for step in range(4):
        if step == 2:
            state, sched = deepcopy(opt.state_dict()), deepcopy(schedule.state_dict())
            opt = optimizer()
            schedule = cspd_scheduler(opt, 40000, .1)
            opt.load_state_dict(state)
            schedule.load_state_dict(sched)
        weights = [torch.randn_like(p) for p in base]
        net(weights).backward()
        reference_lr = reference["cosine_lr"](step, peak, peak / 10, 40000)
        assert abs(opt.param_groups[0]["lr"] - reference_lr) < 1e-14
        for p, grad, refopt in zip(base, weights, expected):
            p.grad = grad.clone()
            refopt.param_groups[0]["lr"] = reference_lr
            refopt.step()
        opt.step()
        opt.zero_grad(set_to_none=True)
        schedule.step()
        with FSDP.summon_full_params(net):
            errors.append(max((a - b).abs().max().item() for a, b in zip(pair, base)))
    final = schedule.lr_lambdas[0](39999) * peak
    assert math.isclose(final, peak / 10) and max(errors) < 3e-6, (errors, final)
    return dict(first_lr=peak, last_lr=final, max_abs_errors=errors, resumed_after_step=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream_train_sp", type=Path)
    args = parser.parse_args()
    dist.init_process_group("gloo")
    refs = author_reference(args.upstream_train_sp)
    result = {name: compare(name, refs) for name in ("adamw", "muon")}
    if dist.get_rank() == 0:
        print(json.dumps(dict(backend="gloo", fsdp_ranks=2, rows=64, results=result)))
    dist.destroy_process_group()
