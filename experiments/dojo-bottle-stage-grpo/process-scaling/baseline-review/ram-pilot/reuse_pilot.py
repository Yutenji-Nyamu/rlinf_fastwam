"""Isolated single-Dojo-worker replay. Keeps Kit alive across a bounded list of fresh training scenes."""
import json
import os
from pathlib import Path
from time import perf_counter


def run_waves(loop, layouts, take_wave):
    """Run in NativeLoop's creating thread. Its outer owner closes the final scene and app."""
    if len(layouts) not in (1, 4) or len(set(layouts)) != len(layouts):
        raise ValueError("Use one baseline layout per process or four distinct layouts in a reused process")
    for wave, layout in enumerate(layouts):
        start = perf_counter()
        if wave:
            loop.last_obs = None
            loop.env.close()
        closed = perf_counter()
        request = dict(mode="train", layout_ids=[layout] * 8, group_size=8, request_id=layout + 1)
        reset = loop.reset(request)
        ready = perf_counter()
        if reset["audit"]["layout_ids"] != request["layout_ids"]:
            raise RuntimeError("Layout replaced; select the same stable layout for both replay arms")
        take_wave(loop, layout, reset, closed - start, ready - closed)


def run_native_pilot(loop):
    init_seconds = perf_counter() - START
    import numpy as np
    import resource

    settings = loop.cfg["ram_reuse_pilot"]
    tape = np.load(settings["action_tape"], allow_pickle=False)
    if tape.dtype != np.float32 or tape.ndim != 3 or tape.shape[0] < 8 or tape.shape[1:] != (50, 14):
        raise ValueError("Expected the existing actions-0.npy with at least eight 50-step, 14-joint commands")
    actions = tape[:8]
    def replay(loop, layout, reset, close_time, reset_time):
        before = reset["obs"]
        context = loop.env.physics_context
        pose, velocity, local = context.get_physx_update_transformations_settings()
        step_at = perf_counter()
        after = loop.step(dict(mode="train", actions=actions, capture_every_action=False))
        step_time = perf_counter() - step_at
        # The formal fast path applies only after reset; a fresh process starts
        # the next camera warmup with the original velocity-writeback setting.
        if layout != settings["layout_ids"][-1]:
            context.set_physx_update_transformations_settings(update_velocities_to_usd=velocity)
        import torch
        free, total = torch.cuda.mem_get_info()
        record = dict(layout=layout, source_layouts=reset["audit"]["layouts"], pid=os.getpid(),
                      completed_action_steps=int(np.asarray(after["counts"]).sum()),
                      after_reset_pose_velocity_local=[bool(pose),bool(velocity),bool(local)],
                      close_s=close_time, reset_s=reset_time, fixed_50_actions_s=step_time,
                      process_max_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
                      gpu_used_after_step_gib=(total-free) / 2**30,
                      native_startup_s=init_seconds if layout == settings["layout_ids"][0] else 0.0)
        # Persist actual pixel and joint arrays; a difference in closed-loop actions can then be checked offline.
        with (loop.output / f"layout-{layout}.npz").open("xb") as stream:
            np.savez(stream, head=before["main_images"], wrists=before["wrist_images"], state=before["states"],
                     task_descriptions=np.asarray(before["task_descriptions"], dtype=str),
                     head_after=after["obs"]["main_images"], wrists_after=after["obs"]["wrist_images"],
                     state_after=after["obs"]["states"], rewards=after["rewards"], success=after["success"],
                     terminations=after["terminations"], truncations=after["truncations"],
                     counts=after["counts"])
        with (loop.output / "reuse-timing.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
    run_waves(loop, settings["layout_ids"], replay)
    return False


def main():
    cfg = json.loads(Path(os.environ["DOJO_GRPO_NATIVE_CONFIG"]).read_bytes())
    pilot = cfg["ram_reuse_pilot"]
    if (cfg["gpu"] not in (5, 6) or cfg["num_envs"] != 8 or cfg["train_sim_processes"] != 1
            or cfg["eval_sim_processes"] != 1 or os.environ.get("DOJO_PRIVATE_GPU_VIEW") != cfg["device_view"]["uuid"]):
        raise ValueError("Use an isolated, device-bound, eight-lane native trial worker on GPU 5 or 6")
    if Path(cfg["output"]).resolve().parent != Path(pilot["case_root"]).resolve():
        raise ValueError("Native output must belong to the isolated pilot case directory")
    import native_entry

    native_entry.NativeLoop.serve = run_native_pilot
    native_entry.main()


if __name__ == "__main__":
    START = perf_counter()
    main()
