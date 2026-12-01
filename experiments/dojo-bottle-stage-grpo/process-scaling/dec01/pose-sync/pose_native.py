"""Replay the existing 700-step bottle tape with native or action-end position writeback."""
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PHYSX = Path.home() / "deployment-20261201/dojo-physx-buffer56"
sys.path.insert(0, str(ROOT))
from pose_switch import ActionWriteback


class Bottles:
    def __init__(self, loop):
        import omni.physics.tensors as tensors
        import omni.usd
        from pxr import Gf, Usd, UsdGeom

        self.scene = tensors.create_simulation_view("numpy")
        self.scene.set_subspace_roots("/")
        self.layout = loop.env.reward_manager.func_parser.layout_manager
        stage = omni.usd.get_context().get_stage()
        self.usd_prims = []
        self.usd_indices = []
        self.xform_cache = lambda: UsdGeom.XformCache(Usd.TimeCode.Default())
        self.transform = Gf.Transform
        self.views = []
        # One trajectory per layout, all four bottles. The replay also compares
        # all lanes' poses at the existing 0/50/150/700-step samples.
        for lane in range(0, loop.n, 8):
            for label in ("bottle0", "bottle1", "bottle2", "bottle3"):
                name = self.layout.get_instance_name(env_idx=lane, label=label)
                body = self.layout.get_scene_object(lane, name)
                view = self.scene.create_rigid_body_view(str(body.prim_path))
                if view.count != 1:
                    raise RuntimeError(f"Expected one PhysX rigid body for {lane}/{label}; got {view.count}")
                if label in ("bottle0","bottle3"):
                    prim = stage.GetPrimAtPath(str(body.prim_path))
                    if not prim.IsValid():
                        raise RuntimeError(f"Missing bottle USD prim at {body.prim_path}")
                    self.usd_prims.append(prim)
                    self.usd_indices.append(len(self.views))
                self.views.append((lane, label, view))

    def read(self):
        task, physx = [], []
        for lane, label, view in self.views:
            xyz, quat = self.layout.get_instance_pose(env_idx=lane,label=label)
            task.append(np.r_[np.asarray(xyz).reshape(3),np.asarray(quat).reshape(4)])
            physx.append(np.asarray(view.get_transforms(),dtype=np.float64).reshape(7).copy())
        # A fresh USD cache per action reads the current stage attributes. It
        # neither reuses the prior action's matrix nor falls back to PhysX.
        cache = self.xform_cache()
        authored = []
        for prim in self.usd_prims:
            xf = self.transform(cache.GetLocalToWorldTransform(prim))
            xyz,quat = xf.GetTranslation(),xf.GetRotation().GetQuat()
            authored.append([*xyz,quat.GetReal(),*quat.GetImaginary()])
        return np.stack(task).astype(np.float64), np.stack(physx), np.asarray(authored,dtype=np.float64)


def record(loop):
    # Import the matched fixed-action baseline from its original directory.
    import importlib.util
    source = importlib.util.spec_from_file_location("initial_physx_replay", PHYSX/"physx_native.py")
    original = importlib.util.module_from_spec(source)
    source.loader.exec_module(original)
    from contextlib import ExitStack
    from unittest.mock import patch

    case = Path(loop.cfg["ram_reuse_pilot"]["case_root"])
    variant = case.name.split("-",1)[1]
    if variant not in ("base","end"):
        raise ValueError(variant)
    reset, step = loop.reset, loop.step
    tasks, bodies, authored, diag_times = [], [], [], []
    targets = {}
    selected = {}
    settings = {}
    completed_chunks = 0

    with ExitStack() as stack:
        def instrument(request):
            packet = reset(request)
            env = loop.env
            simulation = env.sim.sim
            switch = ActionWriteback(env.physics_context, variant=="end")
            reader = Bottles(loop)
            def positions():
                t = perf_counter()
                a,b,c = reader.read()
                tasks.append(a)
                bodies.append(b)
                authored.append(c)
                diag_times.append(perf_counter()-t)
            positions()
            original_action = env.take_action_batch
            original_small_step = simulation.step
            original_reward = env.reward_manager.step
            manager = env.robot_manager
            arms = [(i,manager.robot_key[i]) for i,robot in enumerate(manager.robot_list) if robot.robot_type=="arm"]
            if not arms:
                raise ValueError("No robot arm position targets available for the replay")
            def small_step(*args, **kwargs):
                tick=switch.total_steps+1
                if switch.inside and tick in (1,11,101,501,2001,5001):
                    for i,arm in arms:
                        targets[f"{tick}_arm{i}"]=arm.data.joint_pos_target.detach().cpu().numpy().copy()
                return switch.small_step(original_small_step,*args,**kwargs)
            def score(*args, **kwargs):
                if switch.inside:
                    switch.check_boundary()
                    positions()
                return original_reward(*args, **kwargs)
            stack.enter_context(patch.object(env,"take_action_batch",
                lambda *args,**kwargs:switch.action(original_action,*args,**kwargs)))
            stack.enter_context(patch.object(simulation,"step",small_step))
            stack.enter_context(patch.object(env.reward_manager,"step",score))
            settings.update(switch=switch, reader=reader, ids=packet["audit"]["layout_ids"])
            return packet

        def capture(request):
            nonlocal completed_chunks
            packet = step(request)
            completed_chunks += 1
            if completed_chunks in (4, 14):
                obs = packet["obs"]
                suff = "" if completed_chunks==4 else "_after"
                for name,key in (("head","main_images"),("wrists","wrist_images"),("state","states")):
                    selected[name+suff] = np.array(obs[key],copy=True)
                selected["task_descriptions"] = np.asarray(obs["task_descriptions"],dtype=str)
            return packet

        stack.enter_context(patch.object(loop,"reset",instrument))
        stack.enter_context(patch.object(loop,"step",capture))
        answer = original.record(loop)

    switch = settings["switch"]
    if len(tasks) != switch.actions+1 or not (0<switch.actions<=700) or completed_chunks!=14:
        raise RuntimeError(f"Trace did not match actions and queries: {len(tasks)}, {switch.actions}, {completed_chunks}")
    effective = loop.env.physics_context.get_physx_update_transformations_settings()
    if effective != switch.baseline_flags:
        raise RuntimeError(f"Native settings after replay differ: {effective}")
    reader = settings["reader"]
    np.savez(loop.output/"pose-boundaries.npz",task=np.stack(tasks),physx=np.stack(bodies),
             usd_world=np.stack(authored),usd_indices=np.asarray(reader.usd_indices))
    np.savez(loop.output/"position-targets.npz", **targets)
    labels = settings["ids"][::8]
    with (loop.output/"reuse-timing.jsonl").open("w") as index:
        for i,label in enumerate(labels):
            lanes = slice(8*i,8*i+8)
            np.savez(loop.output/f"layout-{label}.npz", **{k:v[lanes] for k,v in selected.items()})
            print(json.dumps(dict(layout=label)),file=index)
    report_file = loop.output/"physx-result.json"
    report = json.loads(report_file.read_text())
    report.update(variant=variant, actual_actions=switch.actions, actual_physics_steps=switch.total_steps,
                  physics_step_s=switch.physics_s, pose_sample_s=sum(diag_times[1:]),
                  writeback_steps=switch.writes_enabled_at_fetch, first_step_flags=switch.tagged_flags,
                  terminal_flags=effective, boundary_lanes=list(range(0,loop.n,8)), policy_frames=[200,700],
                  usd_labels=[[reader.views[i][0],reader.views[i][1]] for i in reader.usd_indices])
    report_file.write_text(json.dumps(report))
    return answer


if __name__=="__main__":
    cfg=json.loads(Path(os.environ["DOJO_GRPO_NATIVE_CONFIG"]).read_bytes())
    if cfg["gpu"] not in (5,6) or cfg["train_sim_processes"]!=1 or os.environ.get("DOJO_PRIVATE_GPU_VIEW")!=cfg["device_view"]["uuid"]:
        raise ValueError("Expected a private native GPU 5 or 6 worker")
    import native_entry
    native_entry.NativeLoop.serve = record
    native_entry.main()
