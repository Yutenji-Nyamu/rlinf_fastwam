"""Replay the native bottle task, changing only one GPU broadphase buffer."""
import json
import os
from pathlib import Path
import time


def scene_readout():
    import omni.usd
    from omni.physx import get_physx_statistics_interface
    from omni.physx.bindings._physx import PhysicsSceneStats
    from pxr import PhysicsSchemaTools, PhysxSchema, UsdPhysics, UsdUtils

    ctx = omni.usd.get_context()
    stage = ctx.get_stage()
    prim, = [p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
    stats = PhysicsSceneStats()
    api = PhysxSchema.PhysxSceneAPI(prim)
    if not get_physx_statistics_interface().get_physx_scene_statistics(
        UsdUtils.StageCache.Get().Insert(stage).ToLongInt(), PhysicsSchemaTools.sdfPathToInt(str(prim.GetPath())), stats
    ):
        raise RuntimeError("The native scene has no PhysX statistics")
    fields = ("gpu_mem_found_lost_aggregate_pairs", "gpu_mem_found_lost_pairs", "gpu_mem_rigid_contact_count",
              "gpu_mem_rigid_patch_count", "gpu_mem_heap", "gpu_mem_heap_broadphase",
              "gpu_mem_collision_stack", "nb_dynamic_rigids")
    return {"aggregate_capacity":int(api.GetGpuFoundLostAggregatePairsCapacityAttr().Get()),
            **{k:int(getattr(stats,k)) for k in fields if hasattr(stats,k)}}


def record(loop):
    import numpy as np
    import torch

    cfg = loop.cfg
    pilot = cfg["ram_reuse_pilot"]
    opts = cfg["physx_probe"]
    cap = opts["aggregate_capacity"]
    target = loop.output / "physx-result.json"
    result = {"gpu":cfg["gpu"], "requested_capacity":cap, "width":cfg["num_envs"], "readouts":{}, "board_used_gib":[]}
    def write():
        target.write_text(json.dumps(result,indent=2))
    if cap is not None:
        # The native BaseEnv calls setup_sim_cfg immediately before gym.make during its first reset.
        assert loop.env.sim is None and isinstance(cap,int) and cap>0
        orig = loop.env.setup_sim_cfg
        def setup(config):
            orig(config)
            loop.env.sim_cfg.sim.physx.gpu_found_lost_aggregate_pairs_capacity = cap
        loop.env.setup_sim_cfg = setup

    ids = [i for i in pilot["layout_ids"] for _ in range(8)]
    assert len(ids) == cfg["num_envs"] and len(ids) in (8,16)
    started = time.monotonic()
    reset = loop.reset(dict(mode="train",layout_ids=ids,group_size=8,request_id=ids[0]+1))
    result.update(reset_s=time.monotonic()-started, layouts=reset["audit"]["layout_ids"])
    if result['layouts'] != ids:
        raise RuntimeError("A native reset replaced a requested layout")
    def board_sample():
        free,total = torch.cuda.mem_get_info()
        result["board_used_gib"].append(round((total-free)/2**30,4))
    def own_memory(label):
        # A board total also contains unrelated allocations; isolate this process where NVML reports it.
        import subprocess
        try:
            rows = subprocess.check_output(
                ["nvidia-smi", "-i", cfg["device_view"]["uuid"],
                 "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
                text=True, timeout=4,
            )
            for line in rows.splitlines():
                pid, mib = (item.strip() for item in line.split(",", 1))
                if pid == str(os.getpid()) and mib.isdigit():
                    result.setdefault("worker_used_gib", {})[label] = int(mib)/1024
                    break
        except (FileNotFoundError, subprocess.SubprocessError, ValueError):
            pass
    def stats_at(label):
        try:
            stats = scene_readout()
            if cap is not None and stats["aggregate_capacity"]!=cap:
                raise ValueError(f"Native PhysX scene ignored capacity {cap}")
            result["readouts"][label] = stats
        except Exception as exc:
            result["stats_error"]=repr(exc)
            write()
            raise
    stats_at("reset")
    board_sample()
    own_memory("reset")
    trace = {}
    layout = loop.env.reward_manager.func_parser.layout_manager
    def snapshot(idx, obs):
        for k in ("states", "main_images", "wrist_images"):
            val = np.asarray(obs[k])
            trace[f"{idx}_{k}"] = val.copy() if k=="states" else val[...,::8,::8,:].copy()
        poses=[]
        for i in range(len(ids)):
            row=[]
            for label in ("bottle0","bottle1","bottle2","bottle3","dustbin"):
                xyz,quat=layout.get_instance_pose(env_idx=i,label=label)
                row.append(np.r_[np.asarray(xyz).reshape(-1)[:3],np.asarray(quat).reshape(-1)[:4]])
            poses.append(row)
        trace[f"{idx}_poses"]=np.asarray(poses,dtype=float)
    snapshot(0,reset["obs"])
    result['step_s']=0.
    parent=Path(opts.get('tape_dir',Path(pilot['action_tape']).parent))
    chunks=opts.get('chunks',14)
    if not 1<=chunks<=14:
        raise ValueError("Use 1 to 14 recorded action chunks")
    for ix in range(chunks):
        tape=np.load(parent/f"actions-{ix}.npy",allow_pickle=False)[:8]
        assert tape.shape == (8,50,14) and tape.dtype==np.float32
        actions=np.tile(tape,(len(ids)//8,1,1))
        before=time.monotonic()
        after=loop.step(dict(mode="train",actions=actions,capture_every_action=False))
        result['step_s']+=time.monotonic()-before
        for k in ("rewards","success","terminations","truncations","counts"):
            trace[f"{ix+1}_{k}"]=np.array(after[k],copy=True)
        if loop.bottles is not None:
            trace[f"{ix+1}_stage_steps"]=loop.bottles.first_steps.copy()
        board_sample()
        if ix in (0,2,chunks-1):
            snapshot(ix+1, after['obs'])
    stats_at("end")
    own_memory("end")
    result.update(chunks=chunks, sample_peak_gib=max(result['board_used_gib']), samples=len(result['board_used_gib']))
    np.savez(loop.output/"physx-trace.npz", **trace)
    write()
    return False


if __name__ == '__main__':
    cfg=json.loads(Path(os.environ['DOJO_GRPO_NATIVE_CONFIG']).read_bytes())
    if cfg['gpu'] not in (5,6) or cfg['train_sim_processes']!=1 or os.environ.get('DOJO_PRIVATE_GPU_VIEW')!=cfg['device_view']['uuid']:
        raise ValueError('Expected a private native worker on physical GPU 5 or 6')
    import native_entry
    native_entry.NativeLoop.serve=record
    native_entry.main()
