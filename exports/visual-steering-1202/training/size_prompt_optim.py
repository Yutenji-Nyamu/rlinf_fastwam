"""CSPD prompt updates for the two original parameters partitioned by FSDP1."""
import math

import torch
import torch.distributed as dist


def cspd_scheduler(optimizer, steps, floor, last_epoch=-1):
    def multiplier(completed):
        progress = min(completed, steps - 1) / (steps - 1)
        return floor + (1 - floor) * (1 + math.cos(math.pi * progress)) / 2
    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier, last_epoch=last_epoch)


def muon_direction(update):
    """Five Newton–Schulz iterations on a single wide prompt matrix, in FP32."""
    x = update / (update.norm() + 1e-7)
    for _ in range(5):
        gram = x @ x.T
        x = 3.4445 * x + (-4.7750 * gram + 2.0315 * gram @ gram) @ x
    return x * (0.2 * math.sqrt(max(update.shape)))


class ShardedPromptMuon(torch.optim.Optimizer):
    def __init__(self, vision, action, rows, lr, group, widths=(2048, 1024)):
        params = [vision, action]
        super().__init__(params, dict(lr=lr))
        self.group = group
        self.shapes = [(rows, width) for width in widths]
        local = torch.tensor([p.numel() for p in params], device=vision.device)
        lengths = [torch.empty_like(local) for _ in range(dist.get_world_size(group))]
        dist.all_gather(lengths, local, group=group)
        lengths = torch.stack(lengths).cpu()
        if lengths.sum(0).tolist() != [math.prod(shape) for shape in self.shapes]:
            raise ValueError("FSDP shards do not cover both original prompt tables")
        self.offsets = lengths[:dist.get_rank(group)].sum(0).tolist()

    @torch.no_grad()
    def step(self, closure=None):
        value = None
        if closure is not None:
            with torch.enable_grad():
                value = closure()
        group = self.param_groups[0]
        params = group["params"]
        sizes = [math.prod(shape) for shape in self.shapes]
        packed = torch.zeros(sum(sizes), device=params[0].device, dtype=torch.float32)
        tables = packed.split(sizes)
        for p, table, offset in zip(params, tables, self.offsets):
            if p.numel():
                grad = p.grad.detach().float()
                state = self.state[p]
                if "momentum" not in state:
                    state["momentum"] = torch.zeros_like(grad)
                momentum = state["momentum"].mul_(0.95).add_(grad)
                table[offset:offset+p.numel()].copy_(grad.add(momentum, alpha=0.95).reshape(-1))
        # FSDP has already averaged the gradients. SUM only joins disjoint slices.
        dist.all_reduce(packed, group=self.group)
        for p, table, shape, offset in zip(params, tables, self.shapes, self.offsets):
            if p.numel():
                direction = muon_direction(table.view(shape)).reshape(-1)
                p.add_(direction[offset:offset+p.numel()].view_as(p), alpha=-group["lr"])
        return value
