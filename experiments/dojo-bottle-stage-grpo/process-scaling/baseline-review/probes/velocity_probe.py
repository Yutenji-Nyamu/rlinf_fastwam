"""Action-only A/B of PhysX velocity publication on disposable Dojo workers."""
import json
import os


def install(loop):
    variant = os.environ["DOJO_AB_VARIANT"]
    desired = {"velocity-on": True, "velocity-off": False}[variant]
    output = loop.output / "velocity.json"
    events = {}

    def record(label, context, *, original=False):
        pose, speed, local = context.get_physx_update_transformations_settings()
        events[label] = {"update_pose": pose, "update_velocity": speed, "local_velocity": local}
        output.write_text(json.dumps(events))
        if pose != True or speed != (True if original else desired):
            raise RuntimeError(f"{label}: unexpected Dojo writeback settings {events[label]}")
        if events["after_original_reset"]["local_velocity"] != local:
            raise RuntimeError("The velocity coordinate system changed")

    call = loop.step
    count = 0

    def step(request):
        nonlocal count
        count += 1
        context = loop.env.physics_context
        if count == 1:
            record("after_original_reset", context, original=True)
            context.set_physx_update_transformations_settings(update_velocities_to_usd=desired)
            record("after_set", context)
            sim_step = loop.env.sim_step

            def first_physics_step(*args, **kwargs):
                loop.env.sim_step = sim_step
                record("before_first_action_substep", context)
                return sim_step(*args, **kwargs)

            loop.env.sim_step = first_physics_step
        value = call(request)
        if count in (1, 4, 12):
            record(f"after_chunk_{count}", context)
        return value

    loop.step = step
