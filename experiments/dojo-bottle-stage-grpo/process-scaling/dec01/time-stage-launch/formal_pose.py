"""Apply the validated native pose switch only to training robot actions."""
from functools import partial
from pose_switch import ActionWriteback


def take_action(loop, controls, active):
    env = loop.env
    sim = env.sim.sim
    original = sim.step
    switch = getattr(loop, "_formal_pose_switch", None)
    if switch is None:
        switch = loop._formal_pose_switch = ActionWriteback(env.physics_context, end_only=True)
    sim.step = partial(switch.small_step, original)
    try:
        return switch.action(env.take_action_batch, controls, env_idx_list=active)
    finally:
        sim.step = original


def receipt(loop):
    switch = getattr(loop, "_formal_pose_switch", None)
    if switch is None:
        return {}
    return dict(actions=switch.actions, physics_steps=switch.total_steps,
                position_writes=switch.writes_enabled_at_fetch,
                native_flags=switch.tagged_flags)
