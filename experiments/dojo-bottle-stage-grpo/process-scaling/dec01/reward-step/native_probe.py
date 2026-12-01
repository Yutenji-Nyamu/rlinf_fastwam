"""Add per-action scoring diagnostics to the existing 700-action native replay."""
import json
from time import perf_counter

from step_cache import cached_reward_step


def replay(loop, record, *, cache):
    """Call the PhysX replay's record(loop), with identical physics settings in both arms."""
    original_reset = loop.reset
    metrics = dict(cache=cache, reward_steps=0, geometry_calls=0, reward_seconds=0.0)

    def reset(request):
        result = original_reset(request)
        manager = loop.env.reward_manager
        parser = manager.func_parser
        geometry = parser.is_A_on_B_bottom

        def counted(query):
            metrics["geometry_calls"] += 1
            return geometry(query)

        parser.is_A_on_B_bottom = counted
        score = cached_reward_step(manager) if cache else manager.step

        def timed(*args, **kwargs):
            start = perf_counter()
            value = score(*args, **kwargs)
            metrics["reward_seconds"] += perf_counter() - start
            metrics["reward_steps"] += 1
            return value

        manager.step = timed
        return result

    loop.reset = reset
    value = record(loop)
    (loop.output / "reward-step-metrics.json").write_text(json.dumps(metrics, indent=2))
    return value
