"""Run the real RPC simulator with official evaluation layouts and training dynamics."""
import json
import os
from pathlib import Path

from pose_switch import ActionWriteback


def install(native):
    reset, step = native.NativeLoop.reset, native.NativeLoop.step

    def start(loop, request):
        if request["mode"] != "train" or len(request["layout_ids"]) != 16 or request["group_size"] != 1:
            raise ValueError("Expected a 16-lane frozen evaluation using training physics")
        loop.pools["train"] = loop.pools["eval"]
        loop.invalid_layouts["train"] = set(loop.invalid_layouts["eval"])
        packet = reset(loop, request)
        audit = packet["audit"]
        if audit["layout_ids"] != request["layout_ids"] or audit["layouts"] != [
            loop.pools["eval"][i]["digest"] for i in request["layout_ids"]
        ]:
            raise ValueError("Native reset changed the requested evaluation layouts")
        env = loop.env
        sim = env.sim.sim
        switch = ActionWriteback(env.physics_context, loop.cfg["pose_policy_arm"] == "end")
        apply_action, small_step = env.take_action_batch, sim.step
        env.take_action_batch = lambda *a, **kw: switch.action(apply_action, *a, **kw)
        sim.step = lambda *a, **kw: switch.small_step(small_step, *a, **kw)
        loop.pose_switch = switch
        return packet

    def advance(loop, request):
        packet = step(loop, request)
        switch = loop.pose_switch
        flags = loop.env.physics_context.get_physx_update_transformations_settings()
        if flags != switch.baseline_flags:
            raise ValueError("Position writeback did not return to the original settings")
        (loop.output/"writeback.json").write_text(json.dumps(dict(
            arm=loop.cfg["pose_policy_arm"], actions=switch.actions, physics_steps=switch.total_steps,
            pose_writes=switch.writes_enabled_at_fetch, physics_s=switch.physics_s,
            sample_flags=switch.tagged_flags, flags_after_action=flags, renderer=loop.train_renderer,
        )))
        return packet

    native.NativeLoop.reset, native.NativeLoop.step = start, advance


if __name__ == "__main__":
    cfg = json.loads(Path(os.environ["DOJO_GRPO_NATIVE_CONFIG"]).read_text())
    if cfg["gpu"] not in (5,6) or cfg["num_envs"] != 16 or cfg["train_sim_processes"] != 1:
        raise ValueError("Expected a single formal-width simulation worker on GPU 5 or 6")
    if os.environ.get("DOJO_PRIVATE_GPU_VIEW") != cfg["device_view"]["uuid"]:
        raise ValueError("Unexpected native device map")
    import native_entry
    install(native_entry)
    native_entry.main()
