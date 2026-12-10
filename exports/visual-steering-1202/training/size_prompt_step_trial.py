"""Compare candidate 256-row Muon SFT updates before starting the production run."""
import json
from pathlib import Path
import statistics
from types import SimpleNamespace
import time

from size_batch32_trial import launch
from size_vision_trial import summarize, verify

FLAGS = ("size_cache_norm_zero", "size_defer_loss_read", "size_action_loss_only")
MLP_FLAG = "size_saved_mlp_layers"


def set_case(actor, enabled):
    from size_step_boundary_trial import MLP_LAYERS
    for flag in FLAGS:
        actor[flag] = flag in enabled
    actor[MLP_FLAG] = list(MLP_LAYERS) if MLP_FLAG in enabled else []


def configure(config, job):
    if job.name != "prompt-task-256-cspd-muon":
        return
    choice = job / "prompt-step-choice.json"
    if not choice.is_file():
        root = job / "step-trials" / str(time.time_ns())
        (root / "shared").mkdir(parents=True)
        try:
            prior = job.parent / "prompt-task-256-cspd-adamw" / "early-step-choice.json"
            candidates = list(FLAGS)
            if prior.is_file():
                from size_step_boundary_trial import FLAGS as prior_flags
                evidence = json.loads(prior.read_bytes())
                if "cases" in evidence:
                    transfer = dict(prior_flags, save_mlp=MLP_FLAG)
                    candidates = [transfer[name] for name in evidence["enabled"]]
            result = compare(config, root, candidates) if candidates else {"enabled": []}
        except Exception as exc:
            result = {"enabled": [], "error": str(exc)}
        evidence = root / "comparison.json"
        evidence.write_text(json.dumps(result, indent=2))
        pending = choice.with_suffix(".partial")
        pending.write_text(json.dumps({"enabled": result["enabled"], "report": str(evidence)}, indent=2))
        pending.replace(choice)
    selected = json.loads(choice.read_bytes())["enabled"]
    set_case(config.actor, selected)


def compare(config, root, candidates):
    from omegaconf import OmegaConf
    cfg = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
    if not (cfg.actor.get("prompt_length") == 256 and cfg.actor.get("size_prompt_recipe") == "cspd-muon"
            and cfg.actor.get("size_shared_vision_key") and cfg.actor.global_batch_size == 32):
        raise ValueError("Expected the 256-row Muon production recipe and shared feature bank")
    cfg.actor.size_vision_trial_keys = True
    layers = list(cfg.actor.size_retained_layers)
    args = SimpleNamespace(checkpoint=None, output=root, warmup=5, steps=24, profile=False, prompt_length=None)
    result = {"enabled": [], "cases": {}, "steps": args.steps, "warmup": args.warmup}
    timings = {}
    def measure(name, active):
        set_case(cfg.actor, active)
        path, failure = launch(args, cfg, len(layers), 16, layers=layers, case_name=name, probe_kind="vision")
        if failure:
            raise RuntimeError(str(failure))
        rows = [json.loads((path / f"rank-{i}.json").read_bytes()) for i in (0, 1)]
        timings[name] = summarize(rows)
        return rows

    baseline = measure("control", ())
    result["control_windows_s"] = timings["control"]["windows_per_s"]
    def test(name, flags):
        try:
            rows = measure(name, flags)
            diffs = verify({"baseline":baseline, "cached":rows}, 4+args.warmup+args.steps, 256)
            old, new = timings["control"], timings[name]
            half = args.steps // 2
            savings = [statistics.median(old["seconds"][i:i+half])-statistics.median(new["seconds"][i:i+half])
                       for i in (0, half)]
            score = new["windows_per_s"]
            accepted = not diffs and min(savings)>0 and score>1.01*old["windows_per_s"]
            result["cases"][name] = dict(flags=flags, differences=diffs, windows_s=score, half_savings_s=savings, accepted=accepted)
            return (score, list(flags)) if accepted else None
        except (OSError, RuntimeError, ValueError) as exc:
            result["cases"][name] = dict(flags=flags, error=str(exc), accepted=False)
            return None

    passing = []
    for flag in candidates:
        candidate = test(flag, [flag])
        if candidate:
            passing.append(candidate)
    if len(passing)>1:
        combined = test("combined", [flag for _, flags in passing for flag in flags])
        if combined:
            passing.append(combined)
    if passing:
        result["enabled"] = max(passing, key=lambda item:item[0])[1]
    return result
