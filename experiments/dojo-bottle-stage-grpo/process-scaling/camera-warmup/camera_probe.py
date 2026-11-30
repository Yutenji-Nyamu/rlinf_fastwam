"""Time native reset phases in isolated trials, including the embedded last 100 physics ticks."""
from pathlib import Path
from time import perf_counter
from types import MethodType
from textwrap import dedent
import inspect
import json

def instrumented_source(code):
    before = "    for step in range(maxstep):"
    strict = "        if step >= maxstep - window:"
    after = "    num_fail = 0"
    for anchor in (before, strict, after):
        if code.count(anchor) != 1:
            raise ValueError("Native stability loop changed: " + anchor)
    code = code.replace(before, "    full_start = _clock()\n    strict_s = 0.0\n" + before +
                        "\n        if step == maxstep - window: tail_start = _clock()")
    code = code.replace(strict, strict + "\n            strict_start = _clock()")
    code = code.replace(after, """            strict_s += _clock() - strict_start
    now = _clock()
    _mark(stability_s=now-full_start, last100_s=now-tail_start, extra_strict_s=strict_s, gate_steps=maxstep)
""" + after)
    return code


def install(loop):
    env = loop.env
    obs = env.obs_manager
    layout = env.scene_manager.layout_manager
    receipt = {}
    native = type(layout).check_layout_stability
    code = instrumented_source(dedent(inspect.getsource(native)))
    namespace = {**native.__globals__, "_clock":perf_counter, "_mark":receipt.update}
    exec(compile(code,inspect.getfile(native),"exec"), namespace)
    layout.check_layout_stability = MethodType(namespace["check_layout_stability"], layout)

    setup = env.setup_scene
    def timed_setup():
        capture, get_obs, step = obs.render_for_capture, obs.get_obs, env.sim_step
        tick = 0
        in_warmup = False
        capture_times = []
        observation_times = []
        def step_clock(*args, **kw):
            nonlocal tick
            if in_warmup:
                tick += 1
            return step(*args, **kw)
        def capture_clock(*args, **kw):
            start = perf_counter()
            try:
                return capture(*args, **kw)
            finally:
                capture_times.append((tick, perf_counter()-start))
        def obs_clock(*args, **kw):
            start = perf_counter()
            try:
                return get_obs(*args, **kw)
            finally:
                observation_times.append(perf_counter()-start)
        check = layout.check_layout_stability
        def checked(*args, **kw):
            nonlocal in_warmup
            result = check(*args, **kw)
            in_warmup = True
            return result
        layout.check_layout_stability = checked
        obs.render_for_capture, obs.get_obs, env.sim_step = capture_clock, obs_clock, step_clock
        start = perf_counter()
        try:
            return setup()
        finally:
            receipt.update(setup_s=perf_counter()-start, camera_steps=tick, warmup_captures=capture_times,
                           warmup_reads=len(observation_times), warmup_read_s=sum(observation_times))
            layout.check_layout_stability = check
            obs.render_for_capture, obs.get_obs, env.sim_step = capture, get_obs, step
    env.setup_scene = timed_setup
    reset = loop.reset
    def timed_reset(*args, **kw):
        start = perf_counter()
        capture = obs.render_for_capture
        final_captures = []
        def final_clock(*a, **options):
            if "setup_s" not in receipt:
                return capture(*a, **options)
            begin = perf_counter()
            try:
                return capture(*a, **options)
            finally:
                final_captures.append(perf_counter()-begin)
        obs.render_for_capture = final_clock
        try:
            value = reset(*args, **kw)
        finally:
            obs.render_for_capture = capture
        receipt["policy_first_capture_s"] = final_captures
        receipt["reset_s"] = perf_counter()-start
        (loop.output/"camera-timing.json").write_text(json.dumps(receipt))
        return value
    loop.reset = timed_reset
    if loop.output.name.endswith("p1"):
        profile_action(env, loop.output)


def profile_action(env, output):
    """Sample five real joint commands on one of four workers, with the same probe in each arm."""
    import cProfile
    import os
    import pstats
    import time
    import carb.settings
    original = env.take_action_batch
    profiler = cProfile.Profile()
    samples = []
    def measured(*args, **options):
        start, cpu = perf_counter(), time.thread_time()
        result = profiler.runcall(original, *args, **options)
        samples.append([perf_counter()-start, time.thread_time()-cpu])
        if len(samples) == 5:
            env.take_action_batch = original
            stats = pstats.Stats(profiler).stats
            rows = [dict(file=Path(path).name,func=name,calls=value[1],own_s=value[2],inclusive_s=value[3])
                    for (path,line,name),value in stats.items()]
            settings = carb.settings.get_settings()
            keys = ("/plugins/carb.tasking.plugin/threadCount", "/plugins/omni.tbb.globalcontrol/maxThreadCount", "/persistent/physics/numThreads")
            data = dict(command_wall_and_main_cpu_s=samples, cpu_affinity=len(os.sched_getaffinity(0)),
                        thread_limits={k:settings.get(k) for k in keys},
                        inclusive=sorted(rows,key=lambda r:r["inclusive_s"],reverse=True)[:40],
                        own=sorted(rows,key=lambda r:r["own_s"],reverse=True)[:25])
            (output/"physics-sample.json").write_text(json.dumps(data))
        return result
    env.take_action_batch = measured
