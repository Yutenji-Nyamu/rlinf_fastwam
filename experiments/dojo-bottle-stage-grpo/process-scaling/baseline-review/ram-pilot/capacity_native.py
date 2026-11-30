"""Measure one fully rendered 8- or 16-lane native shard with the formal reset and action path."""
import json
import os
from pathlib import Path
import time


def record(loop):
    import numpy as np
    import torch

    cfg = loop.cfg
    opts = cfg["ram_reuse_pilot"]
    ids = [layout for layout in opts["layout_ids"] for _ in range(8)]
    if len(ids) != cfg["num_envs"] or len(ids) not in (8, 16):
        raise ValueError("Expected one 8- or 16-lane shard")
    tape = np.load(opts["action_tape"], allow_pickle=False)[:8]
    if tape.shape != (8, 50, 14) or tape.dtype != np.float32:
        raise ValueError("Expected the formal 50-action tape")
    actions = np.tile(tape, (len(ids)//8, 1, 1))
    def used():
        free, total = torch.cuda.mem_get_info()
        return round((total-free)/2**30, 3)
    init_s = time.monotonic() - START
    t = time.monotonic()
    reset = loop.reset(dict(mode="train", layout_ids=ids, group_size=8, request_id=ids[0]+1))
    reset_s = time.monotonic()-t
    if reset["audit"]["layout_ids"] != ids:
        raise RuntimeError("Different training layouts after native reset")
    reset_used = used()
    t = time.monotonic()
    after = loop.step(dict(mode="train", actions=actions, capture_every_action=False))
    step_s = time.monotonic()-t
    step_used = used()
    # Retain eight identical lanes for a matched image/action-state comparison.
    rows = {}
    for key in ("main_images", "wrist_images", "states"):
        rows[key+"_reset"] = np.asarray(reset["obs"][key])[:8]
        rows[key+"_after"] = np.asarray(after["obs"][key])[:8]
    for key in ("rewards","counts","success","terminations","truncations"):
        rows[key] = np.asarray(after[key])[:8]
    np.savez(loop.output/"capacity-first8.npz", **rows)
    result = dict(width=len(ids), layouts=opts["layout_ids"], pid=os.getpid(), startup_s=init_s,
                  reset_s=reset_s, fixed_50_actions_s=step_s, physical_gpu_used_after_reset_gib=reset_used,
                  physical_gpu_used_after_step_gib=step_used, shapes={k:list(v.shape) for k,v in rows.items()})
    (loop.output/"capacity-native.json").write_text(json.dumps(result))
    return False


if __name__ == "__main__":
    START = time.monotonic()
    cfg = json.loads(Path(os.environ["DOJO_GRPO_NATIVE_CONFIG"]).read_bytes())
    if cfg["gpu"] != 5 or os.environ.get("DOJO_PRIVATE_GPU_VIEW") != cfg["device_view"]["uuid"]:
        raise ValueError("Expected the formal GPU 5 device binding")
    import native_entry
    native_entry.NativeLoop.serve = record
    native_entry.main()
