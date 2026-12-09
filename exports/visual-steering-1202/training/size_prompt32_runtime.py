"""One measured retention choice for the existing 30k→40k sorting prompt job."""
import argparse
from functools import wraps
import json
import os
from pathlib import Path
import subprocess
import time


JOB = Path("/data2/chenyiteng/results/size-ranking-1207/training/prompt-task-32")
PLAN = "retain12-30000-40000.json"
FALLBACK = "retain12-30000-40000-fallback.json"
NAMESPACE = "VisualSteeringSftSize"


def write_json(path, data):
    tmp=path.with_suffix(".partial")
    tmp.write_text(json.dumps(data,indent=2))
    tmp.replace(path)


def complete_checkpoint(job):
    markers=sorted((job/"checkpoints").glob("global_step_*/size_complete.json"),
                   key=lambda m:int(m.parent.name[12:]),reverse=True)
    files=("size_prompt.pt","prompt-rank-0.pt","prompt-rank-1.pt","size_policy.json")
    for saved in markers:
        folder=saved.parent
        step=int(folder.name[12:])
        if not 30000<=step<=40000 or not all((folder/f).is_file() for f in files):
            continue
        policy=json.loads((folder/"size_policy.json").read_text())
        marker=json.loads(saved.read_text())
        if policy.get("kind")=="prompt" and policy.get("stage")=="task" and policy.get("rows")==32 and marker.get("step")==step:
            return folder
    return None


def activate(report_path):
    report=json.loads(report_path.read_text())
    if Path(report["job"]).resolve()!=JOB.resolve() or Path(report["checkpoint"]).resolve()!=(JOB/"checkpoints/global_step_30000").resolve():
        raise ValueError("Expected this job's original 30k reference")
    if complete_checkpoint(JOB) is None:
        raise ValueError("A complete 32-row task prompt checkpoint is required")
    rows={r["mode"]:r for r in report["cases"] if r["status"]=="ok"}
    candidate,base=rows["retain12-micro16"],rows["retain6-micro16"]
    layers=[i for i in range(18) if i%3 in (1,2)]
    if not (candidate["same_inputs"] and candidate["same_start"] and candidate["layers"]==layers and
            candidate["reference"]==base["mode"] and candidate["checked_loss_diffs"]==[0,0] and
            all(candidate[k]["max_abs"]==0 and candidate[k]["ref_nonzero"]>0 for k in ("gradient","update")) and
            candidate["windows_per_s"]>base["windows_per_s"] and report["recipe"]["rows"]==32):
        raise ValueError("Twelve retained layers must improve B32 throughput with both updates identical")
    fallback=list(range(2,18,3))
    for row, expected in ((candidate,layers),(base,fallback)):
        for rank in range(2):
            marker=report_path.parent/row["mode"]/"scratch"/f"activation-policy-rank-{rank}.json"
            receipt=json.loads(marker.read_text())
            if receipt["retained"]!=expected or receipt["micro_batch"]!=16 or receipt["accumulation"]!=1:
                raise ValueError(f"Unexpected production settings in {marker}")
    plan=dict(job=str(JOB), range=[30000,40000], recipe=report["recipe"], micro=16, layers=layers,
              fallback_layers=fallback, comparison=str(report_path.resolve()), windows_per_s=candidate["windows_per_s"],
              allocated_gib=candidate["allocated_gib"], reserved_gib=candidate["reserved_gib"],
              headroom_gib=candidate["headroom_gib"])
    write_json(JOB/PLAN,plan)
    return plan


def configure(cfg, job, run):
    if job.resolve()!=JOB.resolve() or cfg.runner.max_steps!=40000 or not (job/PLAN).is_file():
        return None
    from size_batch32_policy import recipe
    plan=json.loads((job/PLAN).read_text())
    last=complete_checkpoint(job)
    if recipe(cfg)!=plan["recipe"] or last is None:
        return None
    fallback=(job/FALLBACK).is_file()
    cfg.actor.micro_batch_size=16
    cfg.actor.size_paired_flow_draws=False
    cfg.actor.size_retained_layers=plan["fallback_layers"] if fallback else plan["layers"]
    cfg.actor.size_prompt32_oom_dir=None if fallback else str(run.resolve())
    if fallback:
        cfg.actor.size_prompt32_fallback_resume=str(last.resolve())
    return dict(plan, layers=list(cfg.actor.size_retained_layers),
                mode="retain6-micro16-fallback" if fallback else "retain12-micro16")


def record_oom(operation):
    def decorate(fn):
        @wraps(fn)
        def recorded(worker,*args,**kwargs):
            import torch
            try:
                return fn(worker,*args,**kwargs)
            except torch.cuda.OutOfMemoryError as exc:
                directory=worker.cfg.actor.get("size_prompt32_oom_dir")
                logger=worker.cfg.runner.logger
                detail=str(exc).lower()
                cuda_failure="cuda out of memory" in detail or "cuda error: out of memory" in detail
                if directory and cuda_failure and (Path(logger.log_path)/logger.experiment_name).resolve()==JOB.resolve():
                    run=Path(directory)
                    write_json(run/f"oom-rank-{worker._rank}.json",dict(kind="cuda_oom",rank=worker._rank,
                        run=str(run.resolve()),operation=operation,step=worker.global_step,error=str(exc)))
                raise
        return recorded
    return decorate


def read_fallback(job,run):
    outcome=run/"outcome.json"
    if not outcome.is_file():
        return None
    state=json.loads(outcome.read_text())
    if (state.get("namespace")!=NAMESPACE or state.get("cleanup_completed") is not True or
            not state.get("exit_code") or (job/FALLBACK).exists()):
        return None
    folder=complete_checkpoint(job)
    if folder is None:
        return None
    for rank in (0,1):
        saved=run/f"oom-rank-{rank}.json"
        if saved.is_file():
            event=json.loads(saved.read_text())
            if (event.get("kind")=="cuda_oom" and event.get("rank")==rank and event.get("run")==str(run.resolve())
                    and event.get("operation") in ("train","save")):
                return dict(run=str(run.resolve()),checkpoint=str(folder.resolve()),oom=event,cleanup_completed=True)
    return None


def run_with_fallback(command, env, cfg, job, run):
    """Only the scoped 12-layer launch uses an OOM-aware supervisor."""
    from omegaconf import OmegaConf
    with subprocess.Popen(command, env=env) as proc:
        oom_at=None
        while proc.poll() is None:
            if any(run.glob("oom-rank-*.json")):
                if oom_at is None:
                    oom_at=time.monotonic()
                elif time.monotonic()-oom_at>20:
                    proc.terminate()
                    break
            time.sleep(2)
        code=proc.wait()
    if code==0:
        return
    decision=read_fallback(job,run)
    from size_queue_handoff import retiring_parent
    if decision is None:
        raise subprocess.CalledProcessError(code,command)
    write_json(job/FALLBACK,decision)
    if retiring_parent():
        raise subprocess.CalledProcessError(code,command)
    retry=job/"launches"/f"{time.time_ns()}-{os.getpid()}-retain6"
    retry.mkdir()
    selected=configure(cfg,job,retry)
    if not selected or selected["mode"]!="retain6-micro16-fallback":
        raise RuntimeError("Could not restore the measured six-layer recipe")
    write_json(retry/"batch32-choice.json",selected)
    OmegaConf.save(cfg,retry/"size_ranking.yaml")
    cmd=list(command)
    for flag in ("--config-dir","--receipt-dir"):
        cmd[cmd.index(flag)+1]=str(retry)
    print(f"CUDA OOM confirmed and original namespace released; resuming at {decision['checkpoint']} with 6 layers",flush=True)
    subprocess.run(cmd,env=env,check=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison",type=Path)
    print(json.dumps(activate(parser.parse_args().comparison),indent=2))
