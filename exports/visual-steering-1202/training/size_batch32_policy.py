"""Carry a measured B32 prompt configuration into the matching production job."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from unittest.mock import patch


@contextmanager
def paired_flow_draws(model, micro, accumulation):
    """Draw diffusion noise/time once where OpenPI requests them, then slice in sampler order."""
    draw_noise, draw_time = model.sample_noise, model.sample_time
    size = micro * accumulation
    samples = {}
    calls = {"noise":0, "time":0}

    def take(key, generate):
        if key not in samples:
            samples[key] = generate()
        start = calls[key] * micro
        calls[key] += 1
        if start >= size:
            raise ValueError(f"Unexpected extra {key} draw")
        return samples[key][start:start+micro]

    def noise(shape, device):
        if shape[0] != micro:
            raise ValueError("Unexpected action-window batch size")
        return take("noise", lambda: draw_noise((size,*shape[1:]), device))

    def time(count, device):
        if count != micro:
            raise ValueError("Unexpected diffusion-time batch size")
        return take("time", lambda: draw_time(size, device))

    with patch.object(model, "sample_noise", new=noise), patch.object(model,"sample_time",new=time):
        yield
    if any(n != accumulation for n in calls.values()):
        raise ValueError(f"Expected {accumulation} diffusion draws in one complete update: {calls}")


def recipe(cfg):
    return dict(rows=int(cfg.actor.prompt_length), base=str(cfg.actor.model.model_path),
                optimizer=cfg.actor.get("size_prompt_recipe","adamw"), guided=bool(cfg.data.get("size_guided")),
                frozen_prompt=cfg.actor.get("frozen_prompt"), image_augmentation=bool(cfg.actor.model.openpi.sft_image_augmentation),
                sharding=cfg.actor.fsdp_config.sharding_strategy, reduce_dtype=cfg.actor.fsdp_config.mixed_precision.reduce_dtype,
                parameter_dtype=cfg.actor.fsdp_config.mixed_precision.param_dtype, global_batch=int(cfg.actor.global_batch_size))


def policy_path(directory, key):
    digest=hashlib.sha256(json.dumps(key,sort_keys=True).encode()).hexdigest()[:12]
    return Path(directory)/f"prompt-b32-{key['rows']}-{digest}.json"


def apply_measured(cfg, directory):
    key=recipe(cfg)
    path=policy_path(directory,key)
    if not path.is_file():
        return None
    decision=json.loads(path.read_text())
    if decision["recipe"] != key:
        raise ValueError(f"Batch trial does not match this job: {path}")
    cfg.actor.micro_batch_size=decision["micro"]
    cfg.actor.size_retained_layers=decision["layers"]
    cfg.actor.size_paired_flow_draws=decision["micro"] < 16
    return decision


def sufficient_headroom(row):
    return all(f >= max(2.,0.05*total) for f,total in zip(row["headroom_gib"],row["total_gib"]))


def choose(report, reviewed):
    candidates=[]
    for row in report["cases"]:
        if row["status"]!="ok" or not row.get("same_inputs") or not row.get("same_start"):
            continue
        if row["gradient"]["ref_nonzero"] == 0 or row["update"]["ref_nonzero"] == 0:
            continue
        exact=(row["gradient"]["max_abs"]==0 and row["update"]["max_abs"]==0 and
               all(delta==0 for delta in row["checked_loss_diffs"]))
        if not exact and row["mode"] not in reviewed:
            continue
        if not sufficient_headroom(row):
            continue
        candidates.append(row)
    return max(candidates, key=lambda x: x["windows_per_s"], default=None)


def publish(report_path, directory, reviewed):
    report=json.loads(report_path.read_text())
    best=choose(report,reviewed)
    if best is None:
        return None
    key=report["recipe"]
    job=report_path.parent/best["mode"]/"scratch"
    receipts=[json.loads((job/f"activation-policy-rank-{i}.json").read_text()) for i in range(2)]
    layers=receipts[0]["retained"]
    if (layers!=receipts[1]["retained"] or len(set(layers))!=best["retained"] or
            not set(layers).issubset(range(18)) or ("layers" in best and layers!=best["layers"]) or
            any(r["micro_batch"]!=best["micro"] or r["accumulation"]*r["micro_batch"]!=16 for r in receipts)):
        raise ValueError(f"Published policy must reproduce the measured layer and batch choices: {job}")
    evidence=dict(recipe=key, mode=best["mode"], micro=best["micro"], layers=layers, comparison=str(report_path.resolve()),
        windows_per_s=best["windows_per_s"], headroom_gib=best["headroom_gib"], gradient=best["gradient"],
        update=best["update"], reviewed_numerics=best["mode"] in reviewed)
    dest=policy_path(directory,key)
    dest.parent.mkdir(exist_ok=True, parents=True)
    partial=dest.with_suffix(".partial")
    partial.write_text(json.dumps(evidence,indent=2))
    partial.replace(dest)
    return dest


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("--directory",type=Path,required=True)
    p.add_argument("--reviewed",action="append",default=[],help="Numerically inspected mixed-micro candidate")
    args=p.parse_args()
    selected=publish(args.report,args.directory,args.reviewed)
    print(selected or "Existing production settings retained")
