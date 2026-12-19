"""Fixed-16 GAR drawer policy. Only the dedicated GAR rollouts import this module."""
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

B = Path(__file__).resolve().parents[1]
GAR = B / "rlinf/docs/rpent_robotwin_pi05/visual_steering_20261202/gar"
WIDTHS = {0: 6, 6: 1, 7: 6, 13: 1}


def configured_budget():
    raw = os.environ.get("GAR_BUDGET")
    if raw not in ("0", "1", "2", "3", "4"):
        raise ValueError("GAR_BUDGET must be 0, 1, 2, 3 or 4")
    return int(raw)


def unpack(requests):
    """One-based slots within this horizon. Both arm goals are absolute radians."""
    import numpy as np

    actions = np.zeros((len(requests), 50, 14), dtype=np.float32)
    known = np.zeros_like(actions, dtype=bool)
    audits = []
    for i, req in enumerate(requests):
        plan = req["gar"]
        budget, available, goals = plan["budget"], plan["available"], plan["goals"]
        if (req["task"] != "put_object_cabinet" or "prompt_route" in req or
                type(budget) is not int or budget != configured_budget() or
                type(available) is not int or len(goals) != min(budget, available)):
            raise ValueError("Expected a GAR drawer request with a shared budget of 0–4")
        for goal in goals:
            slot, offset = goal["slot"], goal["offset"]
            if (type(slot) is not int or not 1 <= slot <= 50 or type(offset) is not int
                    or offset not in WIDTHS or not goal["role"]):
                raise ValueError("Invalid GAR target location")
            vals = np.asarray(goal["values"], dtype=np.float32)
            pos = i, slot - 1, slice(offset, offset + WIDTHS[offset])
            if vals.shape != (WIDTHS[offset],) or not np.isfinite(vals).all() or known[pos].any():
                raise ValueError("Invalid or repeated GAR control")
            actions[pos] = vals
            known[pos] = True
        audits.append(dict(budget=budget, count=len(goals), cells=int(known[i].sum())))
    return actions, known, audits


def run_fixed(service, rows, predict_group, normalizer):
    """Run in the single batch worker thread. Keep the original image transforms and RNG."""
    import numpy as np
    import torch
    import bridge116 as gar
    from cabinet_policy73 import padded
    from size_policy_service import batched_pi05

    key = batched_pi05.REQUEST_KEY
    requests = [row[key] for row in rows]
    raw, known, audits = unpack(requests)
    model = service.model
    predict = model.predict_action_batch
    sample = service.original_sampler
    device = model.action_in_proj.weight.device
    guided = bool(known.any())
    if guided:
        scaled = normalizer({"actions": raw})["actions"]
        padded_values, mask = padded({"goals": torch.as_tensor(scaled, device=device, dtype=torch.float32)},
                                     torch.as_tensor(known, device=device))
        targets = padded_values["goals"]

    def denoise(*args, **kwargs):
        out = gar._call(model, targets, mask, lambda _: sample(*args, **kwargs))
        out["actions"] = gar.impose(out["actions"], targets, mask)
        return out

    def checked(*args, **kwargs):
        # Keep cabinet_policy73's padding of inputs/noise and its real-row slicing.
        seen = []
        with model.action_in_proj.register_forward_pre_hook(lambda _, x: seen.append(x[0][..., :14])), \
                patch.object(service, "original_sampler", denoise if guided else sample):
            actions, extra = predict(*args, **kwargs)
        if len(seen) != 10:
            raise ValueError(f"Expected M10, got {len(seen)} denoising steps")
        if guided and ((torch.stack(seen) != targets) & mask).any().item():
            raise ValueError("GAR changed a known target during denoising")
        errors = np.abs(actions.detach().cpu().numpy() - raw)
        for i, audit in enumerate(audits):
            peak = float(errors[i][known[i]].max(initial=0))
            if not np.isfinite(peak) or peak > 1e-6:
                raise ValueError(f"Decoded GAR target changed by {peak}")
            audit.update(steps=len(seen), known_max_abs=peak)
        return actions, extra

    # Shallow request copies preserve the per-row audit through the existing JSONL logger.
    marked = [{**row, key: dict(row[key], gar_audit=audit)} for row, audit in zip(rows, audits, strict=True)]
    with patch.object(model, "predict_action_batch", checked):
        answers = predict_group(marked)
    for req, audit, answer in zip(requests, audits, answers, strict=True):
        answer.update(request=req, gar_audit=audit)
    return answers


def configure(checkpoint):
    from omegaconf import OmegaConf
    from openpi import transforms
    from openpi.shared import normalize
    from size_prompts import resolve_policy

    base, weights = resolve_policy(checkpoint)
    meta = json.loads((checkpoint / "size_policy.json").read_bytes())
    cfg = OmegaConf.load(B / "training/config/sidney_sft_base.yaml").actor.model
    if (not meta.get("gar_guided") or meta["kind"] != "full" or meta["update_scope"] != "action_expert"
            or (checkpoint / "size_slots.json").exists() or weights.name != "full_weights.pt"
            or base != Path(cfg.model_path) or cfg.openpi_data.extra_delta_transform
            or cfg.openpi_data.use_quantile_norm):
        raise ValueError("Expected a guided Sidney action expert without prompt slots")
    return transforms.Normalize(normalize.load(Path(cfg.openpi_data.norm_stats_path).parent), use_quantiles=False)


def serve():
    import size_prompts
    from size_policy_service import batched_pi05
    from cabinet_policy73 import WIDTH, policy

    sys.path.insert(0, str(GAR))
    configured_budget()
    original = size_prompts.load_policy_prompts

    def load(model, path):
        from bridge116 import install
        install(model)
        return original(model, path).requires_grad_(False).eval()

    class GarPolicy(policy(False)):
        def __init__(self, checkpoint, repo, seed, max_batch, wait_ms, metrics):
            if max_batch != WIDTH:
                raise ValueError("GAR requires fixed numerical width 16")
            self.gar_normalizer = configure(Path(checkpoint))
            with patch.object(size_prompts, "load_policy_prompts", load):
                super().__init__(checkpoint, repo, seed, max_batch, wait_ms, metrics)

        def _predict_group(self, rows):
            return run_fixed(self, rows, super()._predict_group, self.gar_normalizer)

    batched_pi05.BatchedPi05 = GarPolicy
    batched_pi05.main()


def runtime(card, kind, *args):
    from size_runtime import environment, policy_command
    from size_queue_handoff import retiring_parent

    if retiring_parent():
        raise SystemExit(75)
    cmd = policy_command(list(args))
    if kind != "policy" or Path(cmd[2]).name != "cabinet_policy73.py" or cmd[3:5] != ["serve", "normal"]:
        raise ValueError("Expected the fixed-16 drawer policy")
    cmd[2:5] = [str(Path(__file__).resolve()), "serve"]
    os.chdir(B / "rpent")
    os.execve(cmd[0], cmd, dict(environment(int(card)), GAR_BUDGET=str(configured_budget())))


if __name__ == "__main__":
    if sys.argv[1:2] == ["serve"]:
        del sys.argv[1]
        serve()
    else:
        runtime(*sys.argv[1:])
