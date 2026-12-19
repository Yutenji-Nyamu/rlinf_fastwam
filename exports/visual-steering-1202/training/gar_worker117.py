"""GAR on top of the existing Sidney action-expert SFT worker."""
import json
from pathlib import Path
import shutil
import sys
from types import MethodType

import numpy as np
import torch
from torch.utils._pytree import tree_map
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from rlinf.utils.pytree import register_pytree_dataclasses
from size_worker import SizeWorker

GAR = (Path(__file__).resolve().parents[1] / "rlinf/docs/rpent_robotwin_pi05/visual_steering_20261202/gar")
sys.path.append(str(GAR))
import bridge116
from curriculum116 import probabilities, read
from label114 import draw_mask


def priority_table(manifest):
    """The one raw cache key is also the global official frame number."""
    events = read("label114.json")["events"]
    episodes = read("index112.json")["episodes"]
    assert list(manifest) == ["raw"] and len(manifest["raw"]) == len(events) == len(episodes) == 50
    priority = np.full((13460, 50, 14), 5, dtype=np.uint8)
    offset = 0
    for i, (row, event, ep) in enumerate(zip(manifest["raw"], events, episodes)):
        n = ep["starts"]
        assert event["episode"] == ep["episode"] == i and row["scene"] == f"official-{i}"
        assert row["spans"] == [[0, n]] and offset == row["offset"]
        section = priority[offset:offset+n]
        for k in range(4, 0, -1):
            section[draw_mask(event["spans"], np.arange(n), k)] = k
        offset += n
    assert offset == len(priority)
    return priority


def targets(table, keys, seed, rank, step):
    # Keep the base data and flow RNG streams intact across save/resume.
    rng = np.random.default_rng([117, seed, rank, step])
    requested = rng.choice(5, len(keys), p=probabilities())
    return table[keys] <= requested[:, None, None]


def action_loss(model, data, **kwargs):
    obs, actions, lengths, known = data
    device = next(model.parameters()).device
    register_pytree_dataclasses(obs)
    obs = tree_map(lambda x: torch.as_tensor(x, device=device) if x is not None else None, obs)
    actions = actions.to(device=device, dtype=torch.float32)
    lengths = lengths.to(device)
    idx = torch.arange(actions.size(1), device=device)[None, :]
    valid = idx < lengths[:, None]
    lookup = torch.minimum(idx, lengths[:, None] - 1).long()
    actions = actions.gather(1, lookup[..., None].expand_as(actions))
    if known is not None:
        return bridge116.loss(model, obs, actions, known.to(device), valid)
    errors = PI0Pytorch.forward(model, obs, actions)
    return ((errors[..., :14].mean(-1) * valid).sum(1) / lengths).mean()


class GarWorker(SizeWorker):
    def model_provider_func(self):
        model = super().model_provider_func()
        cfg = self.cfg
        assert cfg.actor.model.openpi.train_expert_only and not cfg.actor.get("prompt_length", 0)
        self.priority = None
        self.hist = np.zeros(5, dtype=np.int64)
        self.step117 = int(Path(cfg.runner.resume_dir).name[12:]) if cfg.runner.resume_dir else 0
        if cfg.actor.gar_parent:
            # Fresh optimizer, same original preprocessing. Strictly restore all
            # AE weights before adding the initially zero marker projection.
            path = Path(cfg.actor.gar_parent) / "actor/model_state_dict/full_weights.pt"
            model.load_state_dict(torch.load(path, map_location="cpu", mmap=True, weights_only=True), strict=True)
            bridge116.install(model)
            self.priority = priority_table(json.loads(Path(cfg.data.size_manifest).read_bytes()))
        model.sft_forward = MethodType(action_loss, model)
        self.job117 = Path(cfg.runner.logger.log_path) / cfg.runner.logger.experiment_name
        self.scope117 = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert not any(p.requires_grad for p in model.paligemma_with_expert.paligemma.parameters())
        return model

    def run_training(self):
        # One local shard probe, following the existing SFT acceptance check.
        if self.step117 != 4:
            return super().run_training()
        samples = [(name, p, p.detach().reshape(-1)[:256].float().clone())
                   for name, p in self.model.named_parameters() if p.requires_grad and p.numel()]
        metrics = super().run_training()
        deltas = [(name, (p.detach().reshape(-1)[:256].float() - before).abs().amax())
                  for name, p, before in samples]
        receipt = dict(step=self.step117, sampled=len(samples))
        for label, word in (("expert", "gemma_expert"), ("marker", "gar_mask_proj")):
            group = [x for name, x in deltas if word in name]
            if group:
                receipt[label] = torch.stack(group).max().item()
        (self.job117 / f"update-rank-{self._rank}.json").write_text(json.dumps(receipt))
        return metrics

    def get_train_model_output(self, batch):
        obs, actions, lengths, keys = batch
        assert len(keys) == self.micro_batch_size == 16 and self.gradient_accumulation == 1
        known = None
        if self.priority is not None:
            mask = targets(self.priority, torch.as_tensor(keys).cpu().numpy(), self.cfg.actor.seed,
                           self._rank, self.step117)
            self.hist += np.bincount(mask[..., [0, 7, 6, 13]].sum((1, 2)), minlength=5)
            known = torch.from_numpy(mask)
        else:
            self.hist[0] += len(keys)
        result = super().get_train_model_output((obs, actions, lengths, known, keys))
        self.step117 += 1
        if self.step117 <= 2 or self.step117 % 500 == 0:
            receipt = dict(step=self.step117, trainable=self.scope117, guidance_since_launch=self.hist.tolist(),
                           parent=self.cfg.actor.gar_parent, batch=len(keys))
            (self.job117 / f"gar-rank-{self._rank}.json").write_text(json.dumps(receipt))
        return result

    def save_checkpoint(self, save_path, step=0):
        super().save_checkpoint(save_path, step)
        saved = Path(save_path).parent
        if self._rank == 0 and saved.name == f"global_step_{step}":
            # Rotate only this run's preceding temporary save, after both ranks
            # finished the new save. All evaluation candidates are permanent.
            root = self.job117 / "checkpoints"
            assert saved.parent == root and (saved / "size_complete.json").is_file()
            policy = saved / "size_policy.json"
            meta = json.loads(policy.read_bytes())
            meta.update(gar_parent=self.cfg.actor.gar_parent, gar_guided=bool(self.cfg.actor.gar_parent))
            temp = policy.with_suffix(".tmp")
            temp.write_text(json.dumps(meta))
            temp.replace(policy)
            old_step = step - self.cfg.runner.save_interval
            old = root / f"global_step_{old_step}"
            if old_step > 0 and old_step not in self.cfg.actor.gar_keep and old.is_dir():
                marker = json.loads((old / "size_complete.json").read_bytes())
                assert marker["stage"] == self.job117.name and marker["step"] == old_step
                assert self.job117.name in ("gar117-raw", "gar117-guided") and old.resolve() == old
                shutil.rmtree(old)
        torch.distributed.barrier()
