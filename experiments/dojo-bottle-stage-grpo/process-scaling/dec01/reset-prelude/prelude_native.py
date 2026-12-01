"""Replay one training action chunk with 10 or 3 static renders before camera warmup."""
import inspect
import json
import os
from pathlib import Path
from textwrap import dedent
from time import perf_counter


def timed_setup_source(source):
    loop = "    for _ in range(10):\n        self.render()"
    if source.count(loop) != 1 or "for idx in range(200):" not in source:
        raise ValueError("Unexpected installed Dojo camera warmup")
    measured = """    start = _clock()
    for _ in range(_static_frames):
        self.render()
    _times.append(_clock() - start)"""
    return source.replace(loop, measured)


def record(loop):
    import numpy as np
    from camera_warmup import setup_scene

    cfg = loop.cfg
    settings = cfg["ram_reuse_pilot"]
    label = Path(settings["case_root"]).name.split("-", 1)[1]
    frames = {"base": 10, "three": 3, "repeat": 10}[label]
    scope = dict(setup_scene.__globals__, _clock=perf_counter, _times=[], _static_frames=frames)
    exec(compile(timed_setup_source(dedent(inspect.getsource(setup_scene))), inspect.getfile(setup_scene), "exec"), scope)
    assert cfg["train_reset_camera_stride"] == 20
    loop.env.setup_scene = lambda: scope["setup_scene"](loop.env, cfg["train_reset_camera_stride"])

    layouts = settings["layout_ids"]
    ids = [i for i in layouts for _ in range(8)]
    assert len(ids) == cfg["num_envs"] and len(ids) in (8, 16)
    t = perf_counter()
    reset = loop.reset(dict(mode="train", layout_ids=ids, group_size=8, request_id=ids[0] + 1))
    elapsed = perf_counter() - t
    if reset["audit"]["layout_ids"] != ids or len(scope["_times"]) != 1:
        raise RuntimeError("Replay must use the same layouts and a single native reset")

    manager = loop.env.reward_manager.func_parser.layout_manager
    def poses():
        rows = []
        for i in range(len(ids)):
            row = []
            for name in ("bottle0", "bottle1", "bottle2", "bottle3", "dustbin"):
                xyz, quat = manager.get_instance_pose(env_idx=i, label=name)
                row.append(np.r_[np.asarray(xyz).reshape(3), np.asarray(quat).reshape(4)])
            rows.append(row)
        return np.asarray(rows)

    initial_poses = poses()
    before = reset["obs"]
    # Save copies before stepping in case the simulator exposes mutable mapped arrays.
    initial = dict(head=np.array(before["main_images"], copy=True), wrists=np.array(before["wrist_images"], copy=True),
                   state=np.array(before["states"], copy=True), task_descriptions=np.asarray(before["task_descriptions"], dtype=str))
    tape = np.load(settings["action_tape"], allow_pickle=False)[:8]
    assert tape.shape == (8, 50, 14) and tape.dtype == np.float32
    actions = np.tile(tape, (len(layouts), 1, 1))
    t = perf_counter()
    after = loop.step(dict(mode="train", actions=actions, capture_every_action=False))
    action_s = perf_counter() - t
    obs = after["obs"]
    trace = dict(**initial, head_after=obs["main_images"], wrists_after=obs["wrist_images"],
                 state_after=obs["states"], poses=initial_poses, poses_after=poses(), actions=actions)
    for key in ("counts", "success", "terminations", "truncations", "rewards"):
        trace[key] = after[key]
    if loop.bottles is not None:
        trace["stage_steps"] = loop.bottles.first_steps
    report = dict(layout_ids=layouts, training_lanes=len(ids), static_renders=frames,
                  static_s=scope["_times"][0], reset_s=elapsed, fixed_action_s=action_s, action_steps=50)
    for i, layout in enumerate(layouts):
        section = slice(8*i, 8*i+8)
        np.savez(loop.output/f"layout-{layout}.npz", **{k:np.asarray(v)[section] for k,v in trace.items()})
    with (loop.output/"reuse-timing.jsonl").open("w") as stream:
        for layout in layouts:
            print(json.dumps(dict(layout=layout, source_layouts=[layout]*8)), file=stream)
    (loop.output/"physx-result.json").write_text(json.dumps(report))
    return False


if __name__ == "__main__":
    import native_entry
    configuration = json.loads(Path(os.environ["DOJO_GRPO_NATIVE_CONFIG"]).read_bytes())
    if configuration["gpu"] not in (5, 6) or configuration["device_view"]["uuid"] != os.environ.get("DOJO_PRIVATE_GPU_VIEW"):
        raise ValueError("Expected the existing private native GPU view")
    native_entry.NativeLoop.serve = record
    native_entry.main()
