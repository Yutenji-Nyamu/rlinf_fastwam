"""Read-only timing around one native reset. Every wrapped call forwards unchanged."""
from collections import Counter
from contextlib import ExitStack
from functools import wraps
import json
from pathlib import Path
from time import perf_counter


def measure(loop, ids, output):
    env = loop.env
    counts, seconds = Counter(), Counter()
    active = []
    switches = {}
    def timed(name, original):
        @wraps(original)
        def call(*args, **kwargs):
            active.append(name)
            started = perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                key = "/".join(active)
                counts[key] += 1
                seconds[key] += perf_counter() - started
                active.pop()
        return call

    def wrap(stack, owner, key, label, factory=None):
        original = getattr(owner, key, None)
        if not callable(original):
            return
        has_own = key in getattr(owner, "__dict__", {})
        try:
            setattr(owner, key, timed(label, factory(original) if factory else original))
        except (AttributeError, TypeError):
            return
        if has_own:
            stack.callback(setattr, owner, key, original)
        else:
            stack.callback(delattr, owner, key)

    def after_sim_created(original):
        def setup(*args, **kwargs):
            sim = env.sim.sim
            switches.update(gui=bool(sim.has_gui()), rtx=bool(sim.has_rtx_sensors()),
                            render_interval=env.sim.cfg.sim.render_interval,
                            decimation=env.sim.cfg.decimation)
            with ExitStack() as parts:
                for owner, key, name in (
                    (env.scene_manager,"apply_saved_poses","apply_poses"),
                    (env.scene_manager.layout_manager,"check_layout_stability","stability"),
                    (env,"sim_step","physics"), (env,"render","outer_render"),
                    (env.obs_manager,"get_obs","assemble_obs"),
                    (env.obs_manager,"render_for_capture","capture_sync"),
                    (sim,"render","sim_render")):
                    wrap(parts, owner, key, name)
                return original(*args, **kwargs)
        return setup

    with ExitStack() as parts:
        wrap(parts, env, "setup_scene", "setup", after_sim_created)
        scene, robot = getattr(env,"scene_manager",None), getattr(env,"robot_manager",None)
        for owner, key in ((env,"_setup_scene"),(env,"_post_setup_scene"),(scene,"reload_scene"),
                           (scene,"reload_env_scene"),(scene,"reset"),
                           (scene,"pre_reset"),(scene,"post_reset"),
                           (getattr(env,"obs_manager",None),"reset"),(robot,"set_origin_endpose"),
                           (robot,"set_robot_init_state"),(getattr(env,"reward_manager",None),"init_state")):
            wrap(parts, owner, key, key)
        start = perf_counter()
        result = env.reset(ids)
        total = perf_counter()-start
    report = dict(reset_s=total, lanes=len(ids), switches=switches,
                  counts=dict(counts), inclusive_s={key:round(s,4) for key,s in seconds.items()})
    try:
        tmp=Path(output).with_suffix(".partial")
        tmp.write_text(json.dumps(report))
        tmp.replace(output)
    except OSError as error:
        print("[reset-profile] receipt:",error,flush=True)
    return result
