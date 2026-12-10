"""Check pad removal, residual aliasing and next-batch CPU feature staging at a real P32 checkpoint."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace

from omegaconf import OmegaConf
from size_batch32_trial import launch
from size_vision_trial import summarize, verify

FLAGS = ("size_trim_text", "size_reuse_residual", "size_prefetch_frames")
MODES = dict(trim=(FLAGS[0],), residual=(FLAGS[1],), transfer=(FLAGS[2],))


def gradient_max(root, case):
    import torch
    maximum = 0.
    for rank in (0, 1):
        filename = f"gradients-rank-{rank}.pt"
        paths = [root / mode / filename for mode in ("reference", case)]
        a, b = [torch.load(path, map_location="cpu", weights_only=True) for path in paths]
        for first, second in zip(a, b, strict=True):
            if first.keys() != second.keys():
                raise ValueError("Gradient layout changed")
            for key, value in first.items():
                if value.numel():
                    maximum = max(maximum, (value.float() - second[key].float()).abs().max().item())
    return maximum


def run(job, checkpoint, output, cfg, requested=None):
    rows = int(cfg.actor.get("prompt_length", 0))
    if (not rows or not cfg.actor.get("size_shared_vision_key") or cfg.actor.micro_batch_size != 16
            or cfg.actor.global_batch_size != 32 or cfg.actor.model.openpi.sft_image_augmentation
            or cfg.data.get("size_guided") or cfg.data.get("size_phase_clip")):
        raise ValueError("Use the native two-GPU prompt recipe with a verified shared vision bank")
    modes = MODES if requested is None else {"validated": tuple(requested)}
    if not all(f in FLAGS for group in modes.values() for f in group):
        raise ValueError("Unknown input optimization")
    training = Path(__file__).resolve().parent
    for group in cfg.cluster.node_groups:
        for environment in group.env_configs:
            for variable in environment.env_vars:
                if "PYTHONPATH" in variable:
                    variable.PYTHONPATH = os.pathsep.join((str(training), str(training.parent/"rlinf"), str(variable.PYTHONPATH)))
    layers = list(cfg.actor.size_retained_layers)
    (output / "shared").mkdir()
    args = SimpleNamespace(checkpoint=checkpoint, output=output, warmup=4, steps=20, profile=False, prompt_length=None)
    cfg.actor.size_vision_trial_keys = True
    cfg.actor.size_profile_input = True
    cfg.actor.size_prompt32_oom_dir = None
    cfg.actor.size_prompt32_fallback_resume = None
    reference = None
    result = dict(job=job.name, checkpoint=checkpoint.name if checkpoint else "initial",
                  prompt_length=rows, layers=layers, timed_updates=args.steps, timings={}, cases={}, active=[])
    def measure(name, flags):
        for flag in FLAGS:
            cfg.actor[flag] = flag in flags
        try:
            folder, fail = launch(args, cfg, len(layers), 16, layers=layers, case_name=name, probe_kind="vision")
        except (RuntimeError, OSError) as error:
            if name == "reference":
                raise
            result["cases"][name] = dict(error=str(error),apply=False)
            return None
        if fail:
            if name == "reference":
                raise RuntimeError(str(fail))
            result["cases"][name] = dict(error=str(fail), apply=False)
            return None
        reports = [json.loads((folder / f"rank-{r}.json").read_bytes()) for r in (0,1)]
        for row in reports:
            widths = row["text_widths"][:2] if FLAGS[0] in flags else [200,200]
            seen=row["observed_text_widths"]
            if (len(seen)!=len(widths) or any(set(values)!={width} for values,width in zip(seen,widths))
                    or row["residual_reuse"] != (FLAGS[1] in flags)):
                error=f"Model used widths {seen} and residual reuse {row['residual_reuse']} in {name}"
                if name=="reference":
                    raise RuntimeError(error)
                result["cases"][name]=dict(error=error,apply=False)
                return None
        times = summarize(reports)
        result["timings"][name] = times
        result["cases"][name] = dict(phase_ms={key:statistics.median(max(pair) for pair in zip(*[
            [sample[key] for sample in r["phase_ms"]] for r in reports])) for key in ("forward","backward","optimizer")},
            text_widths=[r["text_widths"] for r in reports], prefetched=[r["prefetched_batches"] for r in reports])
        if reference is not None:
            case = result["cases"][name]
            diff = verify({"baseline":reference,"cached":reports}, 4+args.warmup+args.steps,rows)
            ref = result["timings"]["reference"]
            savings = [statistics.median(ref["seconds"][i:i+10])-statistics.median(times["seconds"][i:i+10]) for i in (0,10)]
            case.update(exact=not diff,differences=diff,gradient_max_abs=gradient_max(output,name),
                        loss_max_abs=max(abs(r["checked"][i]["loss"]-s["checked"][i]["loss"]) for r,s in zip(reference,reports) for i in (0,1)),
                        half_savings_s=savings,apply=not diff and min(savings)>0 and times["windows_per_s"]>1.01*ref["windows_per_s"])
            if FLAGS[2] in flags and min(case["prefetched"])!=2+args.warmup+args.steps:
                case.update(apply=False,error="Incomplete prefetch coverage")
        else:
            result["device_ops"] = [r.get("device_ops",[]) for r in reports]
            result["linear_modules"] = [r.get("linear_modules",{}) for r in reports]
        return reports
    reference = measure("reference", ())
    for name, flags in modes.items():
        measure(name, flags)
        (output/"comparison.partial.json").write_text(json.dumps(result,indent=2))
    good = [name for name in modes if result["cases"][name].get("apply")]
    if len(good)>1:
        flags = [flag for name in good for flag in modes[name]]
        measure("combined", flags)
        if result["cases"]["combined"].get("apply") and result["timings"]["combined"]["windows_per_s"] >= max(result["timings"][n]["windows_per_s"] for n in good):
            result["active"] = flags
    if good and not result["active"]:
        result["active"] = list(modes[max(good,key=lambda n:result["timings"][n]["windows_per_s"])])
    (output/"comparison.json").write_text(json.dumps(result,indent=2))


def configure(config, job):
    if job.name == "prompt-task-32":
        return
    jobs = {"prompt-task-256-cspd-adamw","prompt-task-64-cspd-adamw","prompt-task-64-cspd-muon","prompt-task-256-cspd-muon"}
    prior = job.parent/"prompt-task-32"/"input-choice.json"
    if job.name not in jobs or not prior.is_file() or not config.actor.get("size_shared_vision_key"):
        return
    flags = json.loads(prior.read_bytes()).get("active", [])
    if not flags:
        return
    # Each new prompt length and optimizer earns its own paired result before production starts.
    import torch
    training=Path(__file__).resolve().parent
    code=hashlib.sha256()
    for path in ("size_input_staging.py","size_vision_cache.py","size_prompts.py","size_worker.py",
                 "upstream/openpi/models_pytorch/gemma_pytorch.py"):
        code.update((training/path).read_bytes())
    scope = dict(rows=int(config.actor.prompt_length), recipe=config.actor.get("size_prompt_recipe"),
                 bank=config.actor.size_shared_vision_key, retained=list(config.actor.size_retained_layers),
                 micro=int(config.actor.micro_batch_size), batch=int(config.actor.global_batch_size),
                 angles=bool(config.actor.get("size_share_joint_angles", False)), requested=flags,
                 model=str(config.actor.model.model_path), torch=str(torch.__version__), cuda=torch.version.cuda,
                 code=code.hexdigest())
    choice = job/"input-choice.json"
    answer = json.loads(choice.read_bytes()) if choice.is_file() else {}
    if answer.get("scope") != scope:
        out = job/"input-trials"/str(time.time_ns())
        out.mkdir(parents=True)
        OmegaConf.save(config,out/"sorting.yaml")
        last = max((p.parent for p in (job/"checkpoints").glob("global_step_*/size_complete.json")),
                   key=lambda p:int(p.name[12:]),default=None)
        try:
            with (out/"trial.log").open("w") as log:
                subprocess.run([sys.executable,"-uB",__file__,str(job),str(last) if last else "initial",
                                str(out),"--flags",*flags],stdout=log,stderr=subprocess.STDOUT,check=True)
            answer = dict(scope=scope, proof=str(out/"comparison.json"),
                          active=json.loads((out/"comparison.json").read_bytes())["active"])
        except (OSError,ValueError,subprocess.CalledProcessError) as exc:
            answer = dict(scope=scope,proof=str(out),active=[],error=str(exc))
        temp=choice.with_suffix(".partial")
        temp.write_text(json.dumps(answer,indent=2));os.replace(temp,choice)
    for flag in FLAGS:
        config.actor[flag]=flag in answer["active"]


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("job",type=Path)
    parser.add_argument("checkpoint")
    parser.add_argument("output",type=Path)
    parser.add_argument("--flags",nargs="+",choices=FLAGS)
    a=parser.parse_args()
    run(a.job,None if a.checkpoint=="initial" else Path(a.checkpoint),a.output,OmegaConf.load(a.output/"sorting.yaml"),a.flags)
