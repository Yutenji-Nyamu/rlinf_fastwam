"""Build the immutable three-camera bank, then check two native B32 updates across a new process."""
import argparse
import json
import math
from pathlib import Path
import time

from omegaconf import OmegaConf


def build(worker, args):
    import torch
    import torch.distributed as dist
    from size_pools import build_loader
    bank = worker.frame_features.shared
    loader, _ = build_loader(worker.cfg, worker._world_size, worker._rank, sequential_frames=bank.total)
    batches = math.ceil(bank.total / worker.cfg.actor.global_batch_size)
    started = time.monotonic()
    if bank.complete_frames() < bank.total:
        worker.model.train()
        with torch.no_grad():
            for i, batch in zip(range(batches), loader):
                worker.get_train_model_output(batch)
                if (i+1) % 100 == 0:
                    print(f"shared vision {i+1}/{batches}", flush=True)
    dist.barrier()
    stats = worker.frame_features.stats()
    if stats["frames"] != bank.total:
        raise RuntimeError(f"Incomplete official frame coverage {stats}")
    report = dict(**stats, seconds=time.monotonic()-started)
    (Path(args.output)/f"rank-{worker._rank}.json").write_text(json.dumps(report))
    return report


def main():
    from size_batch32_trial import launch
    from size_vision_trial import verify, summarize
    p = argparse.ArgumentParser()
    p.add_argument("--job", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    args = p.parse_args()
    args.warmup, args.steps, args.profile, args.prompt_length = 2, 5, False, None
    cfg = OmegaConf.load(sorted(args.job.glob("launches/*/size_ranking.yaml"))[-1])
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"shared").mkdir()
    layers = list(cfg.actor.size_retained_layers)
    reports = {}
    cfg.actor.size_vision_trial_keys = True
    for name, kind, shared in (("baseline","vision",False), ("builder","shared-vision-build",True),
                               ("cached","vision",True)):
        cfg.actor.size_vision_cache_gib = 144 if shared else 0
        cfg.actor.size_shared_vision = shared
        case, fail = launch(args,cfg,len(layers),16,layers=layers,case_name=name,probe_kind=kind)
        if fail:
            raise RuntimeError(f"{name} failed: {fail}")
        reports[name] = [json.loads((case/f"rank-{r}.json").read_bytes()) for r in range(2)]
    # Fully warm from the first two priming calls in the independent reader job.
    differences = verify({n:reports[n] for n in ("baseline","cached")}, 4+args.warmup+args.steps, cfg.actor.get("prompt_length",0))
    build_ids = {r["bank"] for r in reports["builder"]}
    reader_rows = [r["cache"] for r in reports["cached"]]
    if (len(build_ids)!=1 or any(r["bank"] not in build_ids or r["opened_frames"]!=23170 or
                                r["published_views"] for r in reader_rows)):
        differences.append(["shared", "new process did not reuse the complete bank"])
    result = dict(exact=not differences, differences=differences, frames=23170, cameras=3,
                  builder=reports["builder"], baseline=summarize(reports["baseline"]),
                  cached=summarize(reports["cached"]), verified_trainable_elements=
                  sum(r["initial"]["elements"] for r in reports["baseline"]), checkpoint=args.checkpoint.name)
    if not differences:
        result["prompt_reader"] = verify_prompt_reader(args, result["builder"][0]["bank"])
        if not result["prompt_reader"]["exact"]:
            differences.extend(result["prompt_reader"]["differences"])
            result["exact"] = False
    (args.output/"comparison.json").write_text(json.dumps(result,indent=2))
    if differences:
        raise RuntimeError(str(differences))


def verify_prompt_reader(args, bank_key):
    """Reuse the earlier native 32-row receipts and fixed inputs with an independent gated reader."""
    import copy
    import os
    from size_batch32_trial import launch
    from size_vision_trial import verify, summarize
    from size_pools import OUTPUT
    check = json.loads((OUTPUT/"checks/vision-prompt-task-32-latest.json").read_bytes())
    old = Path(check["output"])
    reference = json.loads((old/"comparison.json").read_bytes())
    if not check["eligible"] or not reference["exact"]:
        raise ValueError("The prior prompt comparison must have passed")
    cfg = OmegaConf.load(old/"baseline/size_ranking.yaml")
    probe = copy.copy(args)
    probe.output = args.output/"prompt-reader"
    probe.checkpoint = Path(reference["checkpoint"])
    (probe.output/"shared").mkdir(parents=True)
    for path in (old/"shared").glob("batch-*.pt"):
        os.link(path, probe.output/"shared"/path.name)
    cfg.actor.size_vision_cache_gib = 144
    cfg.actor.size_shared_vision = True
    cfg.actor.size_shared_vision_key = bank_key
    layers = list(cfg.actor.size_retained_layers)
    case, failure = launch(probe,cfg,len(layers),16,layers=layers,case_name="cached-prompt",probe_kind="vision")
    if failure:
        raise RuntimeError(str(failure))
    rows = {mode:[json.loads((folder/f"rank-{r}.json").read_bytes()) for r in range(2)]
            for mode,folder in (("baseline",old/"baseline"),("cached",case))}
    differences = verify(rows,4+probe.warmup+probe.steps,32)
    if any(row["cache"].get("bank")!=bank_key or row["cache"].get("opened_frames")!=23170
           or row["cache"].get("published_views")!=0 for row in rows["cached"]):
        differences.append(["prompt", "expected existing action-expert bank"])
    return dict(exact=not differences,differences=differences,trainable_elements=32*3072,
                original=reference["baseline"]["windows_per_s"],cached=summarize(rows["cached"]),
                checkpoint=probe.checkpoint.name)


if __name__ == "__main__":
    main()
