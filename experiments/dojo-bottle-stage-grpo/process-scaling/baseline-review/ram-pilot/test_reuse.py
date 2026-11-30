"""CPU lifecycle check using SZ1's real EvalEnv/TaskEnv/BaseEnv cleanup and BaseEnv reset methods."""
import ast
import json
from pathlib import Path
import sys
from threading import get_ident
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from reuse_pilot import run_waves


def load_lifecycle(root):
    chunks = ["from __future__ import annotations"]
    for filename, cls, base, methods in (
        ("base", "BaseEnv", "object", {"reset", "close"}),
        ("task", "TaskEnv", "BaseEnv", {"close"}),
        ("eval", "EvalEnv", "TaskEnv", {"close"}),
    ):
        code = (root / f"site-{filename}_env.py").read_text(encoding="utf-8")
        node = next(n for n in ast.walk(ast.parse(code)) if isinstance(n, ast.ClassDef) and n.name == cls)
        node.bases = [ast.Name(id=base, ctx=ast.Load())]
        node.body = [n for n in node.body if isinstance(n, ast.FunctionDef) and n.name in methods]
        assert {n.name for n in node.body} == methods
        chunks.append(ast.unparse(node))
    scope = {}
    exec("\n".join(chunks), scope)
    return scope["EvalEnv"]


def replay(env_class, layouts):
    events = []
    owner = get_ident()

    def log(what):
        assert get_ident() == owner
        events.append(what)

    def callbacks(**names):
        return SimpleNamespace(**{name:lambda *a, label=label, **kw:log(label) for name, label in names.items()})

    kit = ModuleType("omni")
    kit.timeline, kit.usd = ModuleType("omni.timeline"), ModuleType("omni.usd")
    kit.timeline.get_timeline_interface = lambda: callbacks(stop="stop_timeline", set_current_time="zero_timeline")
    kit.usd.get_context = lambda: callbacks(close_stage="close_stage", new_stage="new_stage")

    env = env_class()
    env.config = {}
    env.update_seed = lambda _: None
    env._abort_video_writers = lambda: log("abort_writers")
    env.obs_manager = callbacks(reset="reset_obs")
    env.capture_manager = callbacks(destroy="destroy_capture")
    env.camera_manager = callbacks(destroy="destroy_camera")
    env.robot_manager = callbacks(close="close_robot")
    env.scene_manager = callbacks(close="close_scene")
    def create(_):
        log("new_sim")
        env.sim = callbacks(close="close_sim", reset="reset_sim")
    env.launch_sim = create
    create(None)
    def reset(req):
        assert req["group_size"] == 8 and req["mode"] == "train" and len(set(req["layout_ids"])) == 1
        env.reset(req["layout_ids"])
        return {"audit": {"layout_ids": list(req["layout_ids"])}}
    loop = SimpleNamespace(env=env, reset=reset, last_obs=None)
    cases = []
    def fixed_step(_, layout, reset, *times):
        cases.append(layout)
        log("action")
    with patch.dict(sys.modules, {"omni":kit, "omni.timeline":kit.timeline, "omni.usd":kit.usd}):
        run_waves(loop, layouts, fixed_step)
        env.close()  # native_entry.serve's outer finally, before app.close().
    expected = ["new_sim", "reset_sim", "action", "abort_writers", "reset_obs", "destroy_capture",
                "destroy_camera", "close_robot", "close_scene", "stop_timeline", "zero_timeline",
                "close_sim", "close_stage", "new_stage"]
    assert events == expected * len(layouts)
    assert cases == layouts and env.sim is None
    return dict(layouts=cases, same_creating_thread=True, sim_created=events.count("new_sim"),
                camera_destroyed=events.count("destroy_camera"), stage_closed=events.count("close_stage"),
                final_sim_released=env.sim is None)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshots", type=Path, default=Path(__file__).resolve().parents[2] / "process-scaling" / "settle-planner",
                        help="Directory holding the deployed site-base_env.py, site-task_env.py and site-eval_env.py")
    snapshots = parser.parse_args().snapshots
    cls = load_lifecycle(snapshots)
    layouts = [7, 12, 18, 25]
    print(json.dumps({"fresh": [replay(cls, [n]) for n in layouts],
                      "reuse": replay(cls, layouts)}, indent=2))
