"""Compare retaining 6 or all 18 joint activations at fixed B32, on GPUs 5 and 6."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time

from omegaconf import OmegaConf
import torch

from size_activation_policy import SIX_JOINT_LAYERS
from size_batch32_policy import publish, recipe, sufficient_headroom


HERE = Path(__file__).resolve().parent


def shard_distance(reference, observed, field):
    stats = dict(elements=0, nonzero=0, ref_sq=0., new_sq=0., diff_sq=0., dot=0., max_abs=0.)
    for a, b in zip(reference, observed):
        if a[field].keys() != b[field].keys():
            raise ValueError(f"{field} shard layout changed")
        for key, expected in a[field].items():
            x, y = expected.double(), b[field][key].double()
            if not torch.isfinite(x).all() or not torch.isfinite(y).all():
                raise FloatingPointError(key)
            d = y - x
            stats["elements"] += x.numel()
            stats["nonzero"] += int(x.count_nonzero())
            stats["ref_sq"] += float(x @ x)
            stats["new_sq"] += float(y @ y)
            stats["diff_sq"] += float(d @ d)
            stats["dot"] += float(x @ y)
            stats["max_abs"] = max(stats["max_abs"], float(d.abs().max()))
    ref, new = math.sqrt(stats["ref_sq"]), math.sqrt(stats["new_sq"])
    return dict(elements=stats["elements"], ref_nonzero=stats["nonzero"], ref_norm=ref, candidate_norm=new,
                relative_l2=math.sqrt(stats["diff_sq"])/ref if ref else None,
                cosine=stats["dot"]/(ref*new) if ref*new else None, max_abs=stats["max_abs"])


def summarize(out, reference):
    rows = [json.loads((out/f"rank-{i}.json").read_text()) for i in range(2)]
    original = [json.loads((reference/f"rank-{i}.json").read_text()) for i in range(2)]
    for actual, expected in zip(rows, original):
        for k in ("raw", "initial", "controlled_inputs"):
            if actual[k] != expected[k]:
                raise ValueError(f"Rank {actual['rank']}: {k} changed between cases")
    def load(path):
        return [torch.load(path/f"numerics-rank-{i}.pt", weights_only=True, map_location="cpu") for i in range(2)]
    before, after = load(reference), load(out)
    times = [max(x) for x in zip(*(r["seconds"] for r in rows))]
    if any(len(r["seconds"]) != len(times) for r in rows):
        raise ValueError("Rank iteration counts differ")
    policies=[json.loads((out/f"scratch/activation-policy-rank-{i}.json").read_text()) for i in range(2)]
    if policies[0]["retained"] != policies[1]["retained"]:
        raise ValueError("Rank retention policies differ")
    profile_errors=[json.loads(p.read_text()) for p in sorted(out.glob("oom-rank-*.json"))]
    return dict(status="ok", mode=out.name, reference=reference.name, micro=rows[0]["micro"],
                retained=len(policies[0]["retained"]), layers=policies[0]["retained"],
                windows_per_s=32*len(times)/sum(times),
                median_update_s=statistics.median(times), elapsed_updates_s=times,
                allocated_gib=[r["allocated_bytes"]/2**30 for r in rows],
                reserved_gib=[r["reserved_bytes"]/2**30 for r in rows],
                headroom_gib=[r["headroom_bytes"]/2**30 for r in rows],
                total_gib=[r["total_bytes"]/2**30 for r in rows],
                initial_loss=rows[0]["loss"], loss_abs=abs(rows[0]["loss"]-original[0]["loss"]),
                checked_losses=rows[0]["checked_losses"],
                checked_loss_diffs=[abs(a-b) for a,b in zip(rows[0]["checked_losses"],original[0]["checked_losses"])],
                same_inputs=True, same_start=True, profile_errors=profile_errors,
                gradient=shard_distance(before, after, "gradient"), update=shard_distance(before, after, "delta"))


def launch(args, original, rows, m, *, layers=None, case_name=None, probe_kind='batch32'):
    case = args.output/(case_name or f"retain{rows}-micro{m}")
    case.mkdir()
    cfg = OmegaConf.create(OmegaConf.to_container(original, resolve=True))
    cfg.runner.logger.log_path = str(case)
    cfg.runner.logger.experiment_name = "scratch"
    (case/"scratch").mkdir()
    cfg.runner.resume_dir = None
    cfg.actor.group_name = "SizeBatch32Comparison"
    if layers is None:
        layers = {6:SIX_JOINT_LAYERS,18:range(18)}[rows]
    if len(layers)!=rows or len(set(layers))!=rows or not set(layers).issubset(range(18)):
        raise ValueError(f"Invalid retained layer indices: {layers}")
    cfg.actor.size_retained_layers = list(layers)
    cfg.actor.micro_batch_size = m
    cfg.actor.global_batch_size = 32
    cfg.actor.size_paired_flow_draws = m < 16
    if args.prompt_length:
        cfg.actor.prompt_length = args.prompt_length
    cfg.actor.size_recompute = dict(kind=probe_kind, checkpoint=str(args.checkpoint) if args.checkpoint else None,
                                   output=str(case), shared=str(args.output/"shared"), warmup=args.warmup,
                                   steps=args.steps, profile=args.profile)
    OmegaConf.save(cfg, case/"size_ranking.yaml")
    namespace = "VisualSteeringSftB32" + str(time.time_ns())
    runtime = HERE.parent/"rlinf"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(HERE), str(runtime), os.environ.get("PYTHONPATH","")]),
               JAX_PLATFORMS="cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false", RLINF_PATH_ENV_MERGE_MODE="override",
               RLINF_CODE_WORKING_DIR=str(runtime))
    cmd = [sys.executable, "-uB", str(HERE/"acceptance_driver.py"), "--config-dir", str(case),
           "--config-name","size_ranking","--runtime",str(runtime),"--receipt-dir",str(case),"--namespace",namespace]
    print(f"{case.name}: starting B32 ({m} per GPU, {16//m} microbatches)", flush=True)
    with (case/"trial.log").open("w") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        oom_time = None
        try:
            while proc.poll() is None:
                if any(case.glob("oom-rank-*.json")):
                    if oom_time is None:
                        oom_time = time.monotonic()
                    elif time.monotonic() - oom_time > 20:
                        # A peer can be waiting for NCCL. This driver's TERM handler tears down its own namespace.
                        proc.send_signal(signal.SIGTERM)
                        break
                time.sleep(1)
        finally:
            if sys.exc_info()[0] is not None and proc.poll() is None:
                proc.terminate()
            proc.wait()
    outcome=case/"outcome.json"
    if not outcome.is_file() or not json.loads(outcome.read_text()).get("cleanup_completed"):
        raise RuntimeError(f"Driver cleanup missing, inspect {case}/trial.log")
    if proc.returncode:
        oom = [json.loads(p.read_text()) for p in sorted(case.glob("oom-rank-*.json"))]
        if oom:
            if all(row["part"]=="profile" for row in oom) and all((case/f"rank-{i}.json").is_file() for i in range(2)):
                return case, None
            return case, dict(status="oom", mode=case.name, details=oom)
        raise RuntimeError(f"Driver exit {proc.returncode}, inspect {case}/trial.log")
    return case, None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job", type=Path, required=True, help="Existing prompt-task job with launches/*/size_ranking.yaml")
    p.add_argument("--output", type=Path, required=True, help="Fresh directory for all three isolated jobs")
    p.add_argument("--checkpoint", type=Path, help="Optional completed prompt checkpoint of the same length")
    p.add_argument("--prompt-length", type=int, choices=(8,16,32,64,256))
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--profile", action="store_true", help="Export an extra full-update timeline per rank and case")
    p.add_argument("--install-exact", type=Path, help="Use the measured fastest equal-update policy in this checks directory")
    args=p.parse_args()
    if args.warmup < 2 or args.steps < 3:
        p.error("Use at least two warm-ups and three complete timed B32 updates")
    args.output=args.output.resolve()
    configs=sorted(args.job.glob("launches/*/size_ranking.yaml"))
    if not configs:
        p.error("Job has no saved launch config")
    cfg=OmegaConf.load(configs[-1])
    if not cfg.actor.get("prompt_length") or cfg.data.get("size_guided") or cfg.actor.get("frozen_prompt"):
        p.error("Use a task-prompt job trained on clean raw windows")
    length=args.prompt_length or cfg.actor.prompt_length
    cfg.actor.prompt_length=length
    if args.checkpoint:
        args.checkpoint=args.checkpoint.resolve()
        meta=json.loads((args.checkpoint/"size_policy.json").read_text())
        if meta["rows"]!=length or not (args.checkpoint/"size_complete.json").is_file():
            p.error("Checkpoint must be complete and match the selected prompt length")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"shared").mkdir()
    report=dict(job=str(args.job), config=str(configs[-1]), checkpoint=str(args.checkpoint) if args.checkpoint else None,
                recipe=recipe(cfg),
                prompt_rows=length, global_batch=32, warmup=args.warmup, timed_updates=args.steps, cases=[])
    reference=None
    def run(layers, micro):
        nonlocal reference
        case, result=launch(args,cfg,layers,micro)
        if result is None:
            if reference is None:
                reference=case
                report["reference_micro"]=micro
            result=summarize(case,reference)
        report["cases"].append(result)
        dest=args.output/"comparison.json"
        tmp=dest.with_suffix(".partial")
        tmp.write_text(json.dumps(report,indent=2))
        tmp.replace(dest)
        print(json.dumps(result), flush=True)
        return result["status"]=="ok" and sufficient_headroom(result)
    for micro in (16,8,4,2,1):
        if run(6,micro):
            break
    if reference is None:
        raise RuntimeError("No retained-six reference fits")
    run(18,16)
    for micro in (8,4,2,1):
        if run(18,micro):
            break
    if args.install_exact:
        print(publish(args.output/"comparison.json",args.install_exact,[]) or "Existing production settings retained")


if __name__=="__main__":
    main()
