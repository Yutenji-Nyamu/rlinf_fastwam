"""Instrument only isolated probes; charge nested calls to the innermost operation."""
from functools import wraps
from time import perf_counter
def instrument(loop):
    stack=[]
    for obj,name,label in ((loop.env,'sim_step','physics'),(loop.env,'process_control_info','interpolation'),(loop.env.reward_manager,'step','reward'),(loop.env,'is_episode_end','termination'),(loop.env.obs_manager,'render_for_capture','render')):
        original=getattr(obj,name)
        def wrap(fn,tag):
            @wraps(fn)
            def measured(*a,**kw):
                start=perf_counter();stack.append(0.)
                try:return fn(*a,**kw)
                finally:
                    elapsed=perf_counter()-start
                    exclusive=elapsed-stack.pop()
                    loop.trial_profile[tag]=loop.trial_profile.get(tag,0.)+exclusive
                    if stack:stack[-1]+=elapsed
            return measured
        setattr(obj,name,wrap(original,label))


def instrument_physics_parts(loop):
    # Dojo constructs the Isaac scene during reset. These times are nested in physics.
    coordinator = loop.env.sim
    scene = getattr(coordinator, "scene", None)
    if scene is None or getattr(loop, "_physics_profile_scene", None) is scene:
        return
    loop._physics_profile_scene = scene
    def timed(function, name):
        @wraps(function)
        def call(*args, **kwargs):
            start = perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                loop.trial_profile[name] = loop.trial_profile.get(name, 0.) + perf_counter() - start
        return call
    for obj, method, name in ((scene, "write_data_to_sim", "physics_write"),
                              (getattr(coordinator, "sim", None), "step", "physics_step"),
                              (scene, "update", "physics_update")):
        function = getattr(obj, method, None)
        if callable(function):
            setattr(obj, method, timed(function, name))

