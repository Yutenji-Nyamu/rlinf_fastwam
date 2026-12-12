"""Train per-object visual and language prompts after all three slot-2 evaluations."""
import os
import subprocess
import sys
import time
from pathlib import Path

from omegaconf import OmegaConf, open_dict
from size_official_cohort import read, save
from size_slot2_jobs import B, OUT, TR, FAST as PREVIOUS, HOT, OBJECTS, PARENT

FAST = PREVIOUS.parent / "slot3-training"
REQUEST = FAST / "request.json"
STEPS = 30_000
ROLES = ("final", "best", "early")
PHASES = [f"train slot 3 {name} (30000)" for name in OBJECTS]
BOUNDARY = FAST.parent/"slot2-at-boundary"
if (BOUNDARY/"request.json").exists():
    PHASES[:0] = [f"evaluate slot 2 at chunk end {r} (192)" for r in ROLES]


def select_parent(results):
    scores = {r["model"].removeprefix("slot2-privileged-"): r["success"]
              for r in results if r["model"].startswith("slot2-privileged-") and r["n"] == 192}
    if set(scores) != set(ROLES):
        raise ValueError("Need all three measured slot-2 combinations")
    role = max(ROLES, key=scores.get)
    bank = read(HOT / ("slot2-privileged-" + role) / "size_slots.json")
    assert Path(bank["tables"]["task"]["checkpoint"]).resolve() == PARENT.resolve()
    return dict(role=role, scores=scores, steps=bank["steps"],
                parents={k:bank["tables"]["subtask_"+k]["checkpoint"] for k in OBJECTS})


def paired_windows(name):
    manifest = read(OUT / "size-subtask-pools.json")["objects"][name]
    raw = {r["scene"]:r for r in manifest["raw"]}
    pools = {"raw":[], "marked":[]}
    marked = FAST / "marked-clean50"
    assert (marked / "meta/info.json").is_file() and len(raw) == 50
    for m in manifest["marked"]:
        r = raw[m["scene"]]
        assert r["offset"] == m["offset"] and m["spans"]
        assert all(any(c <= a < b <= d for c,d in r["spans"]) for a,b in m["spans"])
        pools["raw"].append(dict(r, spans=m["spans"]))
        pools["marked"].append(dict(m, root=str(marked)))
    assert len(pools["marked"]) == len({m["scene"] for m in pools["marked"]}) == 50
    return pools


def apply_layout(cfg, layout):
    with open_dict(cfg.actor):
        cfg.actor.micro_batch_size = layout["micro"]
        cfg.actor.size_paired_flow_draws = layout["micro"] < 16
        cfg.actor.size_retained_layers = layout["layers"]
        cfg.actor.size_saved_mlp_layers = layout["mlp_layers"]
        cfg.actor.size_slot2_attention_mode = layout["slot2_attention_mode"]
        if layout["micro"] != 16:
            cfg.actor.pop("size_shared_vision_key", None)
    return cfg


def prepare(name, selection, layout):
    job = OUT/"training"/f"slot3-{name}-256-adamw"
    local = FAST/job.name
    local.mkdir(exist_ok=True, parents=True)
    if not job.exists():
        job.symlink_to(local, target_is_directory=True)
    if job.resolve() != local.resolve():
        raise RuntimeError(f"Slot 3 needs fast working storage: {job}")
    parent = Path(selection["parents"][name])
    assert read(parent/"size_policy.json")["step"] == selection["steps"][name]
    manifest = job/"subtask-windows.json"
    pools = paired_windows(name)
    save(manifest,pools)
    # Use the latest qualified training config, including the shared frozen encoder.
    paths = PREVIOUS/"slot2-large-256-adamw"/"launches"
    cfg = OmegaConf.load(sorted(paths.glob("*/size_ranking.yaml"))[-1])
    cfg.runner.logger.log_path = str(job.parent)
    cfg.runner.logger.experiment_name = job.name
    cfg.runner.resume_dir = None
    cfg.runner.max_steps = STEPS
    cfg.runner.save_interval = 500
    cfg.actor.optim.total_training_steps = STEPS
    cfg.actor.frozen_prompt = str(parent/"size_prompt.pt")
    with open_dict(cfg.actor):
        cfg.actor.size_initial_guide_from_task = True
        cfg.actor.pop("size_profile_update", None)
    cfg.data.size_manifest = str(manifest)
    cfg.data.size_guided = cfg.data.size_phase_clip = True
    apply_layout(cfg,layout)
    assert cfg.actor.global_batch_size == 32 and cfg.actor.prompt_length == 256
    assert cfg.actor.optim.lr == .01 and cfg.actor.optim.min_lr == .001
    assert cfg.actor.size_shared_vision and cfg.actor.size_prompt_recipe == "cspd-adamw"
    recipe = dict(object=name, stage="mark", order=["mark","guide","task"], rows=256, steps=STEPS,
                  frozen=str(parent), initialize="guide", parent_step=selection["steps"][name],
                  windows_per_batch={"raw":16, "marked":16}, manifest=manifest.name, layout=layout,
                  frames_per_pool=sum(b-a for r in pools["marked"] for a,b in r["spans"]))
    save(job/"recipe.json",recipe)
    return job,cfg


def train(q,name,selection,layout):
    job,cfg=prepare(name,selection,layout)
    final=job/"checkpoints"/f"global_step_{STEPS}"
    if not (final/"size_complete.json").exists():
        q.status("slot3_training", object=name, steps=STEPS, directory=str(job), selection=selection["role"])
        run=job/"launches"/str(time.time_ns())
        run.mkdir(parents=True)
        OmegaConf.save(cfg,run/"size_ranking.yaml")
        env=dict(os.environ, PYTHONPATH=os.pathsep.join((str(TR), str(B/"rlinf"), os.environ.get("PYTHONPATH",""))),
                 JAX_PLATFORMS="cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false", RLINF_CODE_WORKING_DIR=str(B/"rlinf"),
                 RLINF_PATH_ENV_MERGE_MODE="override")
        cmd=[q.PY,"-uB",str(TR/"acceptance_driver.py"),"--config-dir",str(run),"--config-name","size_ranking",
             "--runtime",str(B/"rlinf"),"--receipt-dir",str(run),"--namespace","VisualSteeringSftSizeMark"]
        with (run/"driver.log").open("ab") as log:
            subprocess.run(cmd,env=env,cwd=B,stdout=log,stderr=subprocess.STDOUT,check=True)
    import torch
    saved=torch.load(final/"size_prompt.pt",map_location="cpu",weights_only=True)
    parent=torch.load(cfg.actor.frozen_prompt,map_location="cpu",weights_only=True)
    assert saved["order"]==["mark","guide","task"]
    assert all(torch.equal(saved[k][f],parent[k][f]) for k in ("guide","task") for f in ("vision","action"))
    assert (final/"size_complete.json").exists()


def run_if_requested(q):
    if (BOUNDARY/"request.json").exists() and not (BOUNDARY/"complete.json").exists():
        # Use a fresh queue module, even if the parent started before this request.
        subprocess.run([q.PY,"-uB",str(q.OPS/"sort_chunk_compare.py")],cwd=q.B,check=True)
    if not REQUEST.exists() or (FAST/"complete.json").exists():
        return
    request=read(REQUEST)
    assert request["objects"]==list(OBJECTS) and request["steps"]==STEPS
    selection=select_parent(read(q.STATE/"eval192-results.json"))
    parent_file=FAST/"selected.json"
    if parent_file.exists() and read(parent_file)!=selection:
        raise ValueError("Parent changed after the slot-3 queue was frozen")
    save(parent_file,selection)
    policy=FAST/"performance-policy.json"
    if not policy.exists():
        q.status("slot3_validation",object="small",selection=selection["role"],directory=str(FAST))
        env=dict(os.environ,PYTHONPATH=os.pathsep.join((str(TR),str(B/"ops"),str(B/"rlinf"),os.environ.get("PYTHONPATH",""))))
        with (FAST/"validation.log").open("ab") as log:
            subprocess.run([q.PY,"-uB",str(TR/"size_slot3_trial.py")],cwd=B,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    for name in OBJECTS:
        train(q,name,selection,read(policy))
    save(FAST/"complete.json",dict(selection=selection, objects=list(OBJECTS), steps=STEPS))
