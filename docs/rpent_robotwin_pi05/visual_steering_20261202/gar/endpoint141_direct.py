"""Direct-only student. B32, one native SFT forward, full H50; no mixed FM objective."""
from pathlib import Path
from types import MethodType
from unittest.mock import patch

import numpy as np
import torch
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
import size_pools
from size_worker import SizeWorker
from student140 import Student140
from targets140 import choose, on_device


class FullWindows(size_pools.PoolWindows):
    """Keep original frame IDs for both the teacher and frozen-prefix banks."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        rows = self.pools["raw"]
        if self.draw != ("raw",) or len(rows) != 50:
            raise ValueError("Expected the official 50 drawer demonstrations")
        self.ends = np.cumsum([row["spans"][0][1] - 49 for row in rows])
        if self.ends[-1] != 11010 or any(len(r["spans"]) != 1 or
                r["spans"][0][0] or r["spans"][0][1] < 50 for r in rows):
            raise ValueError("Incompatible demonstration lengths")

    def locate(self, ix):
        rng = np.random.default_rng([self.seed, self.start + ix])
        pick = int(rng.integers(self.ends[-1]))
        ep = int(self.ends.searchsorted(pick, side="right"))
        frame = pick - (int(self.ends[ep-1]) if ep else 0)
        return "raw", self.pools["raw"][ep], frame, 50


def pair_bits(z, target):
    # FSDP casts floating-point inputs to BF16 before net.sft_forward runs.
    # Keep the exact FP32 bit patterns without copying or changing FSDP settings.
    if z.dtype != torch.float32 or target.dtype != torch.float32:
        raise TypeError("Expected FP32 noise and teacher actions before FSDP")
    return z.detach().view(torch.int32), target.detach().view(torch.int32)


def read_pair(z, target):
    if z.dtype != torch.int32 or target.dtype != torch.int32:
        raise TypeError("Direct pairs must cross FSDP as int32 views")
    return z.view(torch.float32), target.view(torch.float32)


def forward(net, data, **kwargs):
    obs, *bits = data
    z, target = read_pair(*bits)
    device = next(net.parameters()).device
    if z.shape != target.shape or z.shape[1:] != (50, 32):
        raise ValueError("Expected paired 50x32 inputs")
    t = torch.ones(len(z), device=device, dtype=torch.float32)
    # At t=1 native flow loss gives ||v - (z - T)||^2, i.e. Direct.
    errors = PI0Pytorch.forward(net, on_device(obs, device), target.detach().to(device),
                               noise=z.to(device), time=t)
    return errors[..., :14].float().mean()


def sample_pair(bank, batch, seed, rank, step):
    if not bool((torch.as_tensor(batch[2]) == 50).all()):
        raise ValueError("Refuse truncated windows")
    # Reconstructible, independent of the pool RNG; a replica per row.
    replica = np.random.default_rng([141, seed, rank, step]).integers(
        bank["replicas"], size=len(batch[-1]))
    return choose(bank, batch, torch.from_numpy(replica))


class Direct141(Student140):
    def build_dataloader(self, data_paths, eval_dataset=False):
        if eval_dataset:
            return super().build_dataloader(data_paths, True)
        with patch.object(size_pools, "PoolWindows", FullWindows):
            return super().build_dataloader(data_paths, False)

    def model_provider_func(self):
        net = super().model_provider_func()
        if self.job117.parent.name != "direct141" or self.targets140["replicas"] < 2:
            raise ValueError("Use a dedicated direct141/gar140-student job and multiple paired seeds")
        if self.cfg.runner.resume_dir:
            source = Path(self.cfg.runner.resume_dir)
            if source.parent != self.job117 / "checkpoints":
                raise ValueError("Student checkpoint required")
        net.sft_forward = MethodType(forward, net)
        return net

    def get_train_model_output(self, batch):
        if len(batch[-1]) != 16 or self._world_size != 2 or self.gradient_accumulation != 1:
            raise ValueError("Use B32 with two ranks")
        z, teacher = sample_pair(self.targets140, batch, int(self.cfg.actor.seed),
                                 self._rank, self.step117)
        value = SizeWorker.get_train_model_output(self, (batch[0], *pair_bits(z,teacher), batch[-1]))
        self.loss118.append(float(value[1]["loss"]))
        self.step117 += 1
        return value
