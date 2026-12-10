"""Launch one size-ranking job with the existing two-GPU Sidney driver."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from omegaconf import OmegaConf
from size_pools import OUTPUT, build_manifest, raw_manifest

BASE = Path("/data/chenyiteng/models/rlinf-native/sidney-pi05-robotwin-e49e2ab")
TRAINING = Path(__file__).resolve().parent
RUNTIME = TRAINING.parent / "rlinf"
sys.path.insert(0,str(TRAINING.parent/"ops"))
from size_runtime import FULL_SAVE_INTERVAL, PROMPT_SAVE_INTERVAL, SFT_STEPS, SORTING_STEPS


def action_retention():
    path = OUTPUT/"checks/action-expert-activation.json"
    if path.is_file():
        return json.loads(path.read_bytes())["layers"]
    from size_activation_policy import SIX_JOINT_LAYERS
    return list(SIX_JOINT_LAYERS)

def requested_recompute_trial(output, config, env):
    request = output / "recompute-request.json"
    if not request.is_file():
        return
    dest = OUTPUT / "checks" / f"recompute-{time.time_ns()}"
    dest.mkdir(parents=True)
    request.replace(dest / "request.json")
    job = json.loads((dest / "request.json").read_bytes())
    checkpoint = output / "checkpoints" / f"global_step_{int(job['step'])}"
    trial = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
    trial.runner.logger.log_path = str(dest)
    trial.runner.logger.experiment_name = "scratch"
    (dest / "scratch").mkdir()
    trial.runner.resume_dir = None
    trial.actor.group_name = "SizeRecomputeTrial"
    trial.actor.size_retained_layers = []
    trial.actor.size_recompute = dict(checkpoint=str(checkpoint), output=str(dest))
    OmegaConf.save(trial, dest / "size_ranking.yaml")
    command = [sys.executable, "-uB", str(TRAINING / "acceptance_driver.py"),
               "--config-dir", str(dest), "--config-name", "size_ranking", "--runtime", str(RUNTIME),
               "--receipt-dir", str(dest), "--namespace", "VisualSteeringSftSizeRecompute"]
    with (dest / "trial.log").open("a") as log:
        result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
    print(f"Isolated recompute trial returned {result.returncode} in {dest}", flush=True)
    if result.returncode == 0 and not config.actor.prompt_length:
        from size_action_trial import summarize
        evidence = summarize(dest)
        policy = OUTPUT/"checks/action-expert-activation.json"
        temp = policy.with_suffix(".pending")
        temp.write_text(json.dumps(evidence,indent=2))
        temp.replace(policy)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["raw", "guide", "prompt-task", "prompt-guide"])
    p.add_argument("--model-path", type=Path)
    p.add_argument("--task-prompt", type=Path)
    p.add_argument("--length", type=int, choices=[8,16,32,64,256], default=16)
    p.add_argument("--prompt-recipe", choices=["cspd-adamw", "cspd-muon"])
    p.add_argument("--output", type=Path, help="Job and checkpoints directory")
    p.add_argument("--raw-task", choices=["blocks_ranking_size","put_object_cabinet"],default="blocks_ranking_size")
    p.add_argument("--marked", type=Path, default=OUTPUT / "marked")
    p.add_argument("--feedback",type=Path,action="append",default=[],
                   help="Completed evaluation feedback round to include in the guidance pools")
    p.add_argument("--extra-review", type=Path, action="append", default=[],
                   help="Append a reviewed round with native-success trajectories and fresh seeds")
    p.add_argument("--steps", type=int)
    p.add_argument("--extend-raw", action="store_true",
                   help="Continue the same ordinary expert and optimizer from its complete checkpoint")
    p.add_argument("--extend", action="store_true",
                   help="Raise only the update budget after the previous final checkpoint")
    p.add_argument("--save-every", type=int)
    p.add_argument("--prompt-peak-lr", type=float)
    p.add_argument("--prompt-decay-steps", type=int)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--prepare-only", action="store_true")
    a = p.parse_args()
    guided = a.stage in ("guide", "prompt-guide")
    if a.raw_task!="blocks_ranking_size" and (guided or a.output is None):
        p.error("The cabinet raw job needs its own output directory")
    prompts = a.stage.startswith("prompt-")
    if a.prompt_recipe and (a.stage != "prompt-task" or a.prompt_decay_steps is not None):
        p.error("CSPD uses task prompts and the initial training budget for cosine decay")
    if not prompts and (a.prompt_peak_lr is not None or a.prompt_decay_steps is not None):
        p.error("Prompt learning-rate options require a prompt job")
    if a.prompt_peak_lr is not None and (not math.isfinite(a.prompt_peak_lr) or a.prompt_peak_lr <= 0):
        p.error("Prompt learning rate must be positive and finite")
    if a.prompt_decay_steps is not None and a.prompt_decay_steps < 2:
        p.error("Prompt decay must span at least two updates")
    if a.steps is None:
        a.steps = SFT_STEPS if guided else SORTING_STEPS
    if a.save_every is None:
        a.save_every = PROMPT_SAVE_INTERVAL if prompts else FULL_SAVE_INTERVAL
    if a.steps < 1 or a.save_every < 1 or a.workers < 0:
        p.error("steps and save-every must be positive")
    if a.stage == "guide" and (not a.model_path or not (a.model_path / "actor/model_state_dict/full_weights.pt").is_file()):
        p.error("guide requires the selected raw full checkpoint via --model-path")
    if a.stage == "prompt-guide" and not a.task_prompt:
        p.error("prompt-guide requires the selected first-stage prompt via --task-prompt")
    if a.task_prompt and (a.stage != "prompt-guide" or not (a.task_prompt / "size_prompt.pt").is_file()):
        p.error("--task-prompt must be a completed first-stage prompt")
    base = (a.model_path or BASE).resolve()
    if prompts and a.task_prompt:
        meta = json.loads((a.task_prompt / "size_policy.json").read_text())
        if Path(meta["base_model"]).resolve() != base or meta["stage"] != "task":
            p.error("The first-stage prompt must share the frozen base")
    job = f"{a.stage}-{a.length}" if prompts else f"action-expert-{a.stage}"
    if a.prompt_recipe:
        job += "-" + a.prompt_recipe
    output = (a.output or OUTPUT / "training" / job).absolute()
    output.mkdir(exist_ok=True, parents=True)
    fast_working = False
    if output == OUTPUT / "training" / job and not a.prepare_only:
        from size_fast_storage import enable_job
        fast_working = enable_job(output)
    run = output / "launches" / f"{time.time_ns()}-{os.getpid()}"
    run.mkdir(parents=True)
    sig = output / "recipe.json"
    previous = json.loads(sig.read_bytes()) if sig.exists() else None
    if previous:
        # New reviewed episodes may arrive while this run is paused. Resume
        # using the exact scene/time distribution that produced its checkpoint.
        manifest = output / previous["manifest"]
        pools = json.loads(manifest.read_bytes())
    else:
        pools = build_manifest(a.marked, a.extra_review, a.feedback) if guided else raw_manifest(a.raw_task)
        payload = json.dumps(pools, ensure_ascii=False, separators=(",",":")).encode()
        manifest = output / ("training-pools-" + hashlib.sha256(payload).hexdigest()[:16] + ".json")
        if not manifest.exists():
            manifest.write_bytes(payload)
    config = OmegaConf.load(TRAINING / "config/sidney_sft_base.yaml")
    config.runner.logger.log_path = str(output.parent)
    config.runner.logger.experiment_name = output.name
    config.runner.max_steps = a.steps
    config.runner.save_interval = a.save_every
    config.actor.model.model_path = str(base)
    config.actor.model.openpi.train_expert_only = not prompts
    config.actor.size_original_model = str(BASE)
    config.data.train_data_paths = pools["raw"][0]["root"]
    config.data.size_manifest = str(manifest)
    config.data.size_guided = guided
    config.data.num_workers = a.workers
    from size_activation_policy import SIX_JOINT_LAYERS
    config.actor.size_retained_layers = list(SIX_JOINT_LAYERS) if prompts else action_retention()
    config.actor.size_async_checkpoint = False
    config.actor.prompt_length = a.length if prompts else 0
    cabinet_trial=(a.raw_task=="put_object_cabinet" and job=="prompt-task-256-cspd-adamw")
    if cabinet_trial:
        # Learned prompts leave the three image encoders fixed. Bind this cache to this run's data.
        OmegaConf.update(config,"actor.size_cabinet_profile",True,force_add=True)
        OmegaConf.update(config,"actor.size_vision_cache_gib",48,force_add=True)
    config.actor.frozen_prompt = str(a.task_prompt / "size_prompt.pt") if a.task_prompt else None
    config.actor.group_name = "SizeRankingSFT"
    # Joint SFT calls Q/K/V directly across both towers. Keep shards below that
    # boundary and leave tied input/output embeddings in the same root shard.
    config.actor.fsdp_config.use_orig_params = True
    config.actor.fsdp_config.wrap_policy = dict(
        transformer_layer_cls_to_wrap=["GemmaMLP","SiglipVisionEmbeddings","GemmaRMSNorm","GemmaRotaryEmbedding"],
        no_split_names=["action_in_proj","action_out_proj","time_mlp_in","time_mlp_out"])
    if prompts:
        schedule_steps = (a.prompt_decay_steps if a.prompt_decay_steps is not None else
                          previous.get("schedule_steps", previous["steps"]) if previous else a.steps)
        peak_lr = (a.prompt_peak_lr if a.prompt_peak_lr is not None else
                   previous.get("prompt_peak_lr", 0.2) if previous else 0.2)
        if a.prompt_recipe:
            default_peak = 0.03 if a.prompt_recipe == "cspd-muon" else 0.01
            peak_lr = (a.prompt_peak_lr if a.prompt_peak_lr is not None else
                       previous.get("prompt_peak_lr", default_peak) if previous else default_peak)
            config.actor.size_prompt_recipe = a.prompt_recipe
            config.actor.optim.adam_beta2 = 0.999
        config.actor.optim.lr = peak_lr
        config.actor.optim.min_lr = default_peak / 10 if a.prompt_recipe else peak_lr / 10
        if config.actor.optim.min_lr > peak_lr:
            p.error("Peak learning rate must be at least the recipe's final learning rate")
        config.actor.optim.lr_warmup_steps = 0 if a.prompt_recipe else min(50,max(1,schedule_steps//20))
        if a.prompt_recipe:
            config.actor.optim.lr_scheduler = "cspd_cosine"
        config.actor.optim.total_training_steps = max(2,schedule_steps)
        config.actor.optim.weight_decay = 0
    if prompts and not guided:
        from size_batch32_policy import apply_measured
        measured = apply_measured(config, OUTPUT/"checks")
        if output==OUTPUT/"training"/"prompt-task-32" and a.steps==40000:
            from size_prompt32_runtime import configure
            measured=configure(config,output,run) or measured
        if measured:
            (run/"batch32-choice.json").write_text(json.dumps(measured,indent=2))
    path = str(TRAINING) + ":" + str(RUNTIME)
    group = config.cluster.node_groups[0].env_configs[0]
    for entry in group.env_vars:
        if "PYTHONPATH" in entry:
            entry.PYTHONPATH = path
    # The fixed run directory must identify one model, sampler and optimiser.
    signature = dict(stage=a.stage, update_scope="soft_prompt" if prompts else "action_expert",
                     model=str(base), frozen=config.actor.frozen_prompt,
                     rows=config.actor.prompt_length, manifest=manifest.name, steps=a.steps,
                     save_every=a.save_every)
    if prompts:
        signature["schedule_steps"] = schedule_steps
        if a.prompt_recipe:
            signature["prompt_recipe"] = a.prompt_recipe
        if peak_lr != 0.2:
            signature["prompt_peak_lr"] = peak_lr
    comparable = dict(previous) if previous else {}
    if previous and prompts:
        comparable.setdefault("schedule_steps", previous["steps"])
    if previous and comparable != signature:
        prior_steps = previous["steps"]
        same_recipe = dict(comparable, steps=a.steps) == signature
        saved = [m for m in (output/"checkpoints").glob("global_step_*/size_complete.json")
                 if 0 < int(m.parent.name.removeprefix("global_step_")) <= prior_steps]
        allowed = bool(saved) and (a.extend or (a.extend_raw and a.stage=="raw"))
        if not (allowed and same_recipe and prior_steps<a.steps):
            p.error("Output is already assigned to a different recipe; choose a fresh --output")
    pending = sig.with_suffix(".partial")
    pending.write_text(json.dumps(signature,indent=2))
    pending.replace(sig)
    OmegaConf.save(config,run / "size_ranking.yaml")
    print(json.dumps(dict(output=str(output), counts={k:len(v) for k,v in pools.items()}, **signature)), flush=True)
    if not a.prepare_only:
        env = dict(os.environ, PYTHONPATH=path + ":" + os.environ.get("PYTHONPATH",""),
                   JAX_PLATFORMS="cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                   RLINF_PATH_ENV_MERGE_MODE="override", RLINF_CODE_WORKING_DIR=str(RUNTIME))
        command = [sys.executable,"-uB",str(TRAINING / "acceptance_driver.py"),
                   "--config-dir",str(run),"--config-name","size_ranking","--runtime",str(RUNTIME),
                   "--receipt-dir",str(run),"--namespace","VisualSteeringSftSize"]
        if not guided:
            requested_recompute_trial(output, config, env)
            if not prompts:
                config.actor.size_retained_layers = action_retention()
            from size_vision_experiment import try_requested, configure as configure_vision
            try_requested(output, env)
            configure_vision(config, output)
            from size_rope_trial import configure as configure_rope
            configure_rope(config, output)
            from size_input_trial import configure as configure_inputs
            configure_inputs(config, output)
            if job == "prompt-task-256-cspd-muon":
                from size_prompt_step_trial import configure as configure_step_trial
                configure_step_trial(config, output)
                OmegaConf.update(config,"actor.size_profile_update",1608,force_add=True)
            if cabinet_trial:
                from size_prompt_step_trial import configure as configure_step_trial
                configure_step_trial(config, output)
            elif job == "prompt-task-256-cspd-adamw":
                from size_step_boundary_trial import configure
                configure(config, output)
            OmegaConf.save(config,run / "size_ranking.yaml")
        if fast_working:
            with (output/"storage.log").open("ab") as log:
                subprocess.Popen([sys.executable,"-uB",str(TRAINING/"size_fast_storage.py"),str(output),
                                  str(os.getpid()),str(a.steps)],stdin=subprocess.DEVNULL,stdout=log,stderr=log,
                                 start_new_session=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=""))
        elif not prompts and output==OUTPUT/"training"/job:
            from size_checkpoint_setup import configure_checkpoint_writer
            configure_checkpoint_writer(config, output, env, RUNTIME, OUTPUT)
            OmegaConf.save(config,run / "size_ranking.yaml")
            with (output/"storage.log").open("ab") as log:
                subprocess.Popen([sys.executable,"-uB",str(TRAINING.parent/"ops/size_checkpoint_storage.py"),
                                  job,"--parent",str(os.getpid()),"--target",str(a.steps)],stdin=subprocess.DEVNULL,stdout=log,stderr=log,
                                 start_new_session=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=""))
        if config.actor.get("size_prompt32_oom_dir"):
            from size_prompt32_runtime import run_with_fallback
            run_with_fallback(command,env,config,output,run)
        else:
            subprocess.run(command,env=env,check=True)
        checkpoint = output / "checkpoints" / f"global_step_{a.steps}"
        if not (checkpoint / "size_complete.json").is_file():
            raise RuntimeError(f"Missing final checkpoint {checkpoint}")
        print(json.dumps({"checkpoint":str(checkpoint)}),flush=True)


if __name__ == "__main__":
    from size_queue_handoff import retiring_parent
    if retiring_parent():
        raise SystemExit(75)
    main()
