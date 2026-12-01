"""Export the public subset of the installed Dojo recipe."""
import json
from pathlib import Path
import subprocess


if __name__ == "__main__":
    root = Path.home() / "deployment-20261201/bottle-time256-56"
    plan = json.loads((root / "plan.json").read_bytes())
    script = """import json,sys,yaml
with open(sys.argv[1]) as stream:
    c=yaml.safe_load(stream)
print(json.dumps(c))"""
    raw = subprocess.check_output([plan["python"], "-B", "-c", script, str(root/"config/formal.yaml")])
    cfg = json.loads(raw)
    actor, algo = cfg["actor"], cfg["algorithm"]
    setup = json.loads((root/"prepared.json").read_bytes())
    out = dict(
        base_model=Path(setup["original_model"]).name, initial_checkpoint=setup["resume"],
        phase_limit=cfg["runner"]["max_steps"], algorithm=algo["advantage_mode"],
        update_epochs=algo["update_epoch"], learning_rate=actor["optim"]["lr"],
        clip=[algo["clip_ratio_low"], algo["clip_ratio_high"]], normalize_advantages=algo["normalize_advantages"],
        noise=actor["model"]["openpi"]["noise_level"], noise_method=actor["model"]["openpi"]["noise_method"],
        episodes_per_round=cfg["env"]["train"]["total_num_envs"] * cfg["env"]["train"]["rollout_epoch"],
        task=cfg["env"]["train"]["task_config"]["task_name"], physical_cards=setup["train_gpus"],
        historical_cpu_validation=setup["algorithm_test"], training_started_from_original=setup["resume"] is None,
    )
    for mode in ("train","eval"):
        env=cfg["env"][mode]
        out[mode]={key:env[key] for key in ("group_size","rollout_epoch","total_num_envs","max_episode_steps","seed","use_fixed_reset_state_ids")}
    native=json.loads((root/"native-g5.json").read_bytes())
    out["simulation"]={key:val for key,val in native.items() if key in {
        "num_envs","train_sim_processes","eval_sim_processes","eval_envs_per_card","train_action_end_pose","training_reward",
        "train_renderer","eval_renderer","width64_train_aggregate_pairs_capacity","need_planner","train_reset_camera_stride"}}
    print(json.dumps(out,allow_nan=False))
