"""Record independent task poses and RGB-D on an exact replay of real policy actions."""
import argparse
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--runtime", action="store_true")
    args = parser.parse_args()
    base = Path(__file__).resolve().parents[1]
    if not args.runtime:
        runtime = json.loads((base / "inference-environment.json").read_text())
        if runtime["CUDA_VISIBLE_DEVICES"] != "5" or not runtime.get("RLINF_OPENDW_GPU_SCOPE_MANIFEST"):
            raise ValueError("Expected the existing GPU-5 compute/render profile")
        os.chdir(base / "rpent")
        os.execve(sys.executable, [sys.executable, "-Bu", __file__, *sys.argv[1:], "--runtime"],
                  {**os.environ, **runtime, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                   "RPENT_CAPTURE_CAMERAS": "policy3", "RPENT_RAY_SPP": "32"})
    import numpy as np
    from robots.robotwin.env_server import make_env

    config = json.loads((base / "inference/agent_monitor_smoke_argv.json").read_text())
    plan = json.loads((base / "collection-queue.json").read_text())
    policy = Path(plan["output"]) / "blocks_ranking_size" / f"seed-{args.seed}" / "policy"
    actions = np.load(policy / "executed-policy-actions.npy")
    dest = args.output / str(args.seed)
    dest.mkdir(parents=True, exist_ok=True)
    env = make_env("blocks_ranking_size", config[config.index("--task-config") + 1],
                   args.seed, os.environ["ROBOTWIN_ASSETS_PATH"], 1200)
    try:
        _, info = env.reset(env_idx=[0], env_seeds=[args.seed])
        assert info["episode_status"]["actual_seed"] == args.seed
        sub = env._sub_env(0)
        meta = env.get_camera_meta("head")
        np.savez(dest / "camera.npz", K=meta["intrinsic_K"], E=meta["extrinsic_cv"])
        n = 0
        with (dest / "poses.jsonl").open("w") as trace:
            while True:
                with sub.lock:
                    task = sub.task
                    native = bool(task.check_success())
                    blocks = {name: getattr(task, f"block{i}").get_pose().p.tolist()
                              for i, name in enumerate(("large", "middle", "small"), 1)}
                    state = env._robot_state(sub)
                rgb, depth = env.render_camera("head", depth=True)
                if n == 0:
                    ref = np.load(policy / "native_steps/policy/step-000000.npz")
                    mean_abs_rgb = float(np.abs(rgb.astype(float) - ref["head"]).mean())
                    qdelta = float(np.max(np.abs(state["qpos_target14"] - ref["qpos_target14"])))
                    if mean_abs_rgb > 5 or qdelta > .001:
                        raise RuntimeError(f"Replay start differs: RGB MAE={mean_abs_rgb}, qdelta={qdelta}")
                np.savez_compressed(dest / f"frame-{n:04d}.npz", rgb=rgb, depth=depth)
                row = dict(step=n, blocks=blocks, native=native, initial_rgb_mae=mean_abs_rgb,
                           grippers={a: state[a + "_gripper"] for a in ("left","right")},
                           tcp={a: state[a + "_tcp_pose"][:3].tolist() for a in ("left","right")})
                trace.write(json.dumps(row) + "\n")
                trace.flush()
                if n == len(actions) or native:
                    break
                # No expert or model call. Only the actions actually executed in this seed.
                stop = min(n + 25, len(actions))
                _, _, _, _, details = env.chunk_step(actions[n:stop], action_type="qpos")
                executed = details[0]["executed_actions"]
                if executed == 0:
                    break
                n += executed
        receipt = dict(seed=args.seed, replay_steps=n, original_steps=len(actions),
                       original_success=bool(json.loads((policy/"collection.json").read_text())["policy_status"]["eval_success"]),
                       replay_success=native, initial_rgb_mae=mean_abs_rgb, initial_qpos_delta=qdelta)
        (dest / "done.json").write_text(json.dumps(receipt))
        print(json.dumps(receipt), flush=True)
    finally:
        env.offload(clear_cache=True)


if __name__ == "__main__":
    main()
