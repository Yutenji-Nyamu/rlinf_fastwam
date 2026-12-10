"""Run a requested frozen-feature A/B, then apply only the measured recipe to that job."""
import json
from pathlib import Path
import subprocess
import sys
import time

from size_pools import OUTPUT


def write(path, data):
    pending = path.with_suffix(".partial")
    pending.write_text(json.dumps(data, indent=2))
    pending.replace(path)


def decision(report):
    rows = report["cold_start_sampler"][-1]
    warm = rows["fully_cached_updates"]
    cold = rows["steps"] - warm
    old, new = report["baseline"], report["cached"]
    gain = 32/old["windows_per_s"] - 32/new["windows_per_s"]
    # Each priming pass observes two B32 batches with previously unseen frames.
    cold_cost = max(0, (max(new["prime_seconds"]) - max(old["prime_seconds"])) / 2)
    seconds = warm*gain - cold*cold_cost
    return dict(eligible=bool(report["exact"] and gain>0 and seconds>0),
                forecast_steps=rows["steps"], warm_updates=warm, cold_updates=cold,
                warm_saved_s_per_step=gain, cold_extra_s_per_step=cold_cost,
                estimated_saved_s=seconds)


def record_policy(job, dest, target, report):
    choice=decision(report)
    if choice["eligible"]:
        write(job/"vision-cache-policy.json",dict(benchmark=str(dest/"comparison.json"),
              retained=report["retention"], target=target, limit_gib=144,
              manifest=json.loads((job/"recipe.json").read_bytes())["manifest"],**choice))
    return choice


def try_requested(output, env):
    shared_request = output/"shared-vision-request.json"
    if shared_request.is_file():
        checks = OUTPUT/"checks"
        dest = checks/f"shared-vision-{time.time_ns()}"
        shared_request.replace(dest.with_suffix(".request"))
        checkpoint = max((p.parent for p in (output/"checkpoints").glob("global_step_*/size_complete.json")),
                         key=lambda p:int(p.name[12:]))
        cmd = [sys.executable,"-uB",str(Path(__file__).with_name("size_shared_vision_trial.py")),
               "--job",str(output),"--checkpoint",str(checkpoint),"--output",str(dest)]
        with dest.with_suffix(".log").open("w") as log:
            outcome = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        receipt = dict(output=str(dest), exit_code=outcome.returncode, approved=False)
        if outcome.returncode == 0:
            report = json.loads((dest/"comparison.json").read_bytes())
            receipt.update(approved=report["exact"] and report["cached"]["windows_per_s"] > report["baseline"]["windows_per_s"],
                           bank=report["builder"][0]["bank"])
        write(checks/"shared-vision-policy.json",receipt)
    request = output/"vision-trial-request.json"
    if not request.is_file():
        return
    checks = OUTPUT/"checks"
    claim = checks/f"vision-request-{time.time_ns()}.json"
    request.replace(claim)
    for name, target in (("action-expert-raw",50000), ("prompt-task-32",40000)):
        job = OUTPUT/"training"/name
        dest = checks/f"vision-{name}-{time.time_ns()}"
        receipt = dict(job=name, output=str(dest), state="starting")
        status = checks/f"vision-{name}-latest.json"
        write(status,receipt)
        try:
            markers = (job/"checkpoints").glob("global_step_*/size_complete.json")
            checkpoint = max((p.parent for p in markers), key=lambda p:int(p.name[12:]))
            remaining = target-int(checkpoint.name[12:])
            if remaining <= 0:
                receipt["state"]="already_finished"
                continue
            command = [sys.executable,"-uB",str(Path(__file__).with_name("size_vision_trial.py")),
                       "--job",str(job),"--checkpoint",str(checkpoint),"--output",str(dest),
                       "--coverage-steps",str(remaining)]
            with dest.with_suffix(".log").open("w") as log:
                result=subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            receipt.update(state="finished", exit_code=result.returncode)
            if result.returncode:
                continue
            report = json.loads((dest/"comparison.json").read_bytes())
            receipt.update(record_policy(job,dest,target,report))
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            receipt.update(state="error",error=str(exc))
        finally:
            write(status,receipt)


def configure(cfg, job):
    shared = OUTPUT/"checks/shared-vision-policy.json"
    eligible_job = job.name in {"action-expert-raw","prompt-task-32","prompt-task-256-cspd-adamw",
                                "prompt-task-64-cspd-adamw","prompt-task-64-cspd-muon","prompt-task-256-cspd-muon"}
    if eligible_job and shared.is_file() and not cfg.data.size_guided and not cfg.actor.model.openpi.sft_image_augmentation:
        result = json.loads(shared.read_bytes())
        if result["approved"]:
            cfg.actor.size_vision_cache_gib = 144
            cfg.actor.size_shared_vision = True
            cfg.actor.size_shared_vision_key = result["bank"]
            return
    path = job/"vision-cache-policy.json"
    if not path.is_file():
        return
    policy = json.loads(path.read_bytes())
    if (policy["eligible"] and not cfg.data.size_guided and not cfg.actor.model.openpi.sft_image_augmentation
        and cfg.runner.max_steps==policy["target"] and Path(cfg.data.size_manifest).name==policy["manifest"]
        and list(cfg.actor.size_retained_layers)==policy["retained"]):
        cfg.actor.size_vision_cache_gib=policy["limit_gib"]
