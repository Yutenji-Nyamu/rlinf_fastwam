"""Two measured fast paths for the Dojo GRPO training workers."""
import json
import os
from pathlib import Path
import time


def prepare_training(loop):
    from env.robot_manager import robot_manager

    # Compile only the three real methods used in the cross-over experiment,
    # in the installed RoboDojo module's namespace. Bind to this manager so
    # the official environment package and separately launched evals stay native.
    path = Path(__file__).with_name("training_control_methods.py")
    scope = {**vars(robot_manager), "_CONTROL_STATE_REUSE": True}
    exec(compile(path.read_text(), str(path), "exec"), scope)
    manager = loop.env.robot_manager
    for name in ("get_joint", "get_end_effector_real_val", "control_robot"):
        setattr(manager, name, scope[name].__get__(manager, type(manager)))
    loop._set_training_velocity = True


def begin_training_actions(loop):
    context = loop.env.physics_context
    context.set_physx_update_transformations_settings(update_velocities_to_usd=False)
    pose, velocity, local = context.get_physx_update_transformations_settings()
    loop._set_training_velocity = False
    manager = loop.env.robot_manager
    names = ("get_joint", "get_end_effector_real_val", "control_robot")
    record = dict(time=time.time(), pid=os.getpid(), mode=loop.mode,
                  control_state_reuse=all(getattr(manager, name).__func__.__globals__.get("_CONTROL_STATE_REUSE") is True
                                          for name in names),
                  update_pose=pose, update_velocity=velocity, local_velocity=local)
    try:
        path = loop.output / "fast-native-active.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record))
        tmp.replace(path)
    except OSError as error:
        print(f"[dojo-grpo] fast-path receipt: {error}", flush=True)
