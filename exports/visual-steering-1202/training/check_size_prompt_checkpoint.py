"""Two CPU/Gloo ranks exercise the exact FSDP prompt save, resume and serving loader."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
import torch
from omegaconf import OmegaConf
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from size_prompts import PromptPair, load_policy_prompts, portable_weights, resolve_policy
from size_worker import SizeWorker


class PromptFixture(nn.Module):
    pi05 = True

    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1), requires_grad=False)

    def embed_prefix(self, *args):
        raise NotImplementedError

    def embed_suffix(self, *args):
        raise NotImplementedError

    def forward(self):
        return sum(p.float().square().mean() for p in self.size_prompts.parameters() if p.requires_grad)


def same_tables(left, right):
    return left["order"] == right["order"] and all(
        torch.equal(left[n][k], right[n][k]) for n in left["order"] for k in ("vision", "action"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--output",type=Path,help="Separate directory for measured save and reload receipts")
    a = p.parse_args()
    torch.distributed.init_process_group("gloo")
    rank = torch.distributed.get_rank()
    assert torch.distributed.get_world_size() == 2
    results = []
    for filename in ("task8.pt", "task-check.pt", "task32.pt", "guide-check.pt"):
        saved = torch.load(a.directory / filename, map_location="cpu", weights_only=True)
        core = PromptFixture()
        core.size_prompts = nn.ModuleDict({k: PromptPair(**saved[k], trainable=i == 0)
                                           for i, k in enumerate(saved["order"])})
        model = FSDP(core, use_orig_params=True, device_id=torch.device("cpu"))
        optimizer = torch.optim.AdamW([v for v in model.parameters() if v.requires_grad], lr=1e-3)
        scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1)
        model().backward()
        optimizer.step()
        scheduler.step()
        stage = saved["order"][0]
        rows = saved[stage]["vision"].shape[0]
        folder = (a.output or a.directory / "accept-prompt-shard") / f"{stage}-{rows}"
        (folder / "actor").mkdir(parents=True, exist_ok=True)
        cfg = OmegaConf.create(dict(actor=dict(prompt_length=rows, frozen_prompt=stage == "guide",
            model=dict(model_path="/data/chenyiteng/models/rlinf-native/sidney-pi05-robotwin-e49e2ab")),
            runner=dict(logger=dict(experiment_name=f"accept-{stage}-{rows}"))))
        worker = SimpleNamespace(model=model, optimizer=optimizer, lr_scheduler=scheduler, cfg=cfg, _rank=rank)
        with FSDP.summon_full_params(model, recurse=False, writeback=False):
            target = portable_weights(model.module)
        SizeWorker.save_checkpoint(worker, folder / "actor", 1)
        with torch.no_grad():
            for param in model.parameters():
                if param.requires_grad:
                    param.zero_()
        SizeWorker.load_checkpoint(worker, folder / "actor")
        with FSDP.summon_full_params(model, recurse=False, writeback=False):
            assert same_tables(target, portable_weights(model.module))
        replica = PromptFixture()
        _, weights = resolve_policy(folder)
        load_policy_prompts(replica, weights)
        assert same_tables(target, portable_weights(replica))
        marker=json.loads((folder/"size_complete.json").read_bytes())
        results.append(dict(stage=stage, rows=rows, ranks=2, tables=len(saved["order"]) * 2,
                            save_seconds=marker.get("save_seconds"),resume_exact=True,serving_tables_exact=True))
    if rank == 0:
        ((a.output or a.directory) / "prompt-shard-check.json").write_text(json.dumps(results, indent=2))
        print(json.dumps(results), flush=True)
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
