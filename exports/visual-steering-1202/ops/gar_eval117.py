"""Select a drawer action expert by full fixed-16, H50/M10 execution.

    python gar_eval117.py select --output <selection> <ckpt> [<ckpt> ...]
    python gar_eval117.py select --zero-guidance --output <another> <gar-ckpt> ...

The second command tests autonomous behavior after guided training. No episode
loads a prompt, trajectory, target, or cached score from another checkpoint.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import size_experiment_queue as q

TASK = "put_object_cabinet"
WEIGHTS = "actor/model_state_dict/full_weights.pt"


def serve_zero():
    """Strictly load the extra bias-free GAR projection. Its input is all zero."""
    import torch
    import size_prompts
    from cabinet_policy73 import serve

    original = size_prompts.load_policy_prompts

    def load(model, path):
        proj = model.action_in_proj
        model.gar_mask_proj = torch.nn.Linear(
            14, proj.out_features, bias=False, device=proj.weight.device, dtype=proj.weight.dtype
        ).requires_grad_(False)
        return original(model, path)

    with patch.object(size_prompts, "load_policy_prompts", load):
        serve(False)


def zero_runtime(card, kind, *args):
    from size_runtime import environment, policy_command
    from size_queue_handoff import retiring_parent

    if retiring_parent():
        raise SystemExit(75)
    cmd = policy_command(list(args))
    if kind != "policy" or Path(cmd[2]).name != "cabinet_policy73.py" or cmd[3:5] != ["serve", "normal"]:
        raise ValueError("Expected the fixed-16 drawer policy")
    cmd[2:5] = [str(Path(__file__).resolve()), "serve-zero"]
    os.chdir(q.B / "rpent")
    os.execve(cmd[0], cmd, environment(int(card)))


def candidate(path, output, mode):
    path = path.resolve(strict=True)
    meta = q.read(path / "size_policy.json")
    step = int(meta["step"])
    if (meta["kind"], meta["update_scope"]) != ("full", "action_expert") or (
            Path(meta["base_model"]).resolve() != q.BASE.resolve() or (path / "size_slots.json").exists()):
        raise ValueError(f"Expected a Sidney drawer action expert without prompts at {path}")
    if path.name.startswith("global_step_") and path.name != f"global_step_{step}":
        raise ValueError(f"Step mismatch at {path}")
    weights = (path / WEIGHTS).stat()
    identity = f"{output}:{path}:{weights.st_size}:{weights.st_mtime_ns}"
    tag = hashlib.sha256(identity.encode()).hexdigest()[:12]
    label = f"gar117-{mode}-{step}-{tag}" + q.CABINET_PROTOCOL
    return dict(label=label, checkpoint=str(path), step=step, mode=mode)


def audit(folder, bank, stats):
    requests = set()
    for f in folder.glob("batches-g*.jsonl"):
        for line in f.read_bytes().splitlines():
            for r in json.loads(line)["requests"]:
                if r["numerical_width"] != 16 or "prompt_route" in r or r["task"] != TASK:
                    raise ValueError(f"Unexpected policy request {r}")
                requests.add((r["seed"], r["call"], r["noise_seed"]))
    failed, calls = [], 0
    for seed in bank["seeds"]:
        case = folder / f"seed-{seed}"
        initial = q.read(case / "initial.json")
        result = q.read(case / "result.json")
        text = bank["by_seed"][str(seed)]["text"]
        if (initial["checkpoint"] != stats["checkpoint"] or initial["task"] != TASK or
                (initial["horizon"], initial["denoising_steps"], initial["limit"]) != (50, 10, 700) or
                "slot_scheduler" in initial or result["seed"] != seed or result["condition"] != "A" or
                result["goal"] != text or result["language_protocol"] != bank["sha256"]):
            raise ValueError(f"Unexpected protocol in {case}")
        chunks = (case / "chunks.jsonl").read_bytes().splitlines()
        if not chunks or len(chunks) != result["calls"]:
            raise ValueError(f"Missing calls in {case}")
        for i, line in enumerate(chunks, 1):
            c = json.loads(line)
            digest = hashlib.sha256(f"{TASK}:{seed}:{i}".encode()).digest()
            noise = int.from_bytes(digest[:8], "big") % (2**63 - 1)
            if (noise != c["noise_seed"] or (seed, i, noise) not in requests or
                    "route" in c or c["guidance"] is not None or c["instruction"] != text):
                raise ValueError(f"Unexpected model inputs in {case}, call {i}")
        calls += len(chunks)
        if not result["native_success"]:
            failed.append(seed)
    if (stats["n"] != len(bank["seeds"]) or stats["n"] != 192 or
            stats["language_protocol"] != bank["sha256"] or stats["success"] != 192 - len(failed) or
            stats["callbacks"] or stats["interventions"] or stats["agent_errors"]):
        raise ValueError(f"Invalid score in {folder}")
    return dict(failed=sorted(failed), calls=calls, numerical_width=16, results=str(folder))


def select(output, checkpoints, zero_guidance=False):
    output = output.resolve()
    mode = "zero" if zero_guidance else "ae"
    specs = [candidate(p, output, mode) for p in dict.fromkeys(checkpoints)]
    _, bank = q.cohort("formal", specs[0]["label"])
    if bank["task"] != TASK or q.CARDS != (5, 6):
        raise ValueError("Expected the frozen drawer protocol on GPUs 5 and 6")
    manifest = output / "candidates.json"
    if manifest.exists() and q.read(manifest) != specs:
        raise ValueError(f"Different selection exists in {output}")
    q.save(manifest, specs)
    launch = q.start_service

    def start(stack, cmd, port, log):
        if zero_guidance:
            cmd[1] = str(Path(__file__).resolve())
        return launch(stack, cmd, port, log)

    reports = []
    with patch.dict(os.environ, CABINET_BATCH_MODE="fixed16"), patch.object(q, "start_service", start), \
            patch.object(q, "EVALUATION", output / "rollouts"), patch.object(q, "OUT", output.parent):
        for spec in specs:
            label = spec["label"]
            stats = q.evaluate(label, Path(spec["checkpoint"]), "A", "formal")
            checks = audit(q.EVALUATION / label / "formal/A", bank, stats)
            report = {**spec, **stats, **checks}
            q.save(output / f"{label}.json", report)
            reports.append(report)
            print(label, report["success"], "/ 192", flush=True)
    # Caller puts preferred candidates first for ties. Only publish after all audits.
    best = max(reports, key=lambda r: r["success"])
    q.save(output / "selected.json", best)
    return best


if __name__ == "__main__":
    if sys.argv[1:2] == ["serve-zero"]:
        del sys.argv[1]
        serve_zero()
    elif sys.argv[2:3] == ["policy"]:
        zero_runtime(*sys.argv[1:])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("command", choices=["select"])
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--zero-guidance", action="store_true")
        parser.add_argument("checkpoints", nargs="+", type=Path)
        args = parser.parse_args()
        select(args.output, args.checkpoints, args.zero_guidance)
