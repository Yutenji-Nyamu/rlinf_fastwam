"""Small native probes after the timed rollout. They never run in a learner."""
import json
import os
from pathlib import Path
import time

def measure_bbox(loop):
    import numpy as np
    from bottle_geometry import reuse_bottom
    from utils.transformer import calc_polygon

    p = loop.env.reward_manager.func_parser
    l = p.layout_manager
    original = l.get_instance_bbox_vertices
    cache = {}
    def static_box(inst_name, env_idx):
        key=(env_idx,inst_name)
        if key in cache: return cache[key]
        kind = l.instance_type_by_env[env_idx].get(inst_name)
        if kind and kind.lower() in ("rigid","geometry"):
            metadata=l.object_records_by_type[kind.capitalize()].metadata_by_env[env_idx].get(inst_name) or {}
            vertices=metadata.get("geometry",{}).get("oriented_bbox",{}).get("vertices")
            if vertices is not None:
                v=np.asarray(vertices,dtype=float).reshape(-1,3)
                cache[key]=v
                return v
        return original(inst_name=inst_name,env_idx=env_idx)

    import collections
    samples = collections.Counter()
    def paired(args):
        orders=("original","cached") if samples["pairs"]%2 else ("cached","original")
        results = {}
        try:
            for mode in orders:
                l.get_instance_bbox_vertices=static_box if mode=="cached" else original
                t=time.perf_counter()
                results[mode]=reuse_bottom(p,args,calc_polygon)
                samples[mode+"_s"]+=time.perf_counter()-t
        finally:
            l.get_instance_bbox_vertices=original
        samples["pairs"]+=1
        samples["positives"]+=bool(results["original"])
        samples["mismatches"]+=(results["original"]!=results["cached"])
        return results["original"]
    return p,paired,samples,cache

def cuda_timeline(loop, actions, folder):
    import torch
    from torch.profiler import ProfilerActivity, profile, record_function
    sim=loop.env.sim.sim
    old=sim.step
    def measured(*args,**kwargs):
        with record_function("dojo_native_physics_step"):
            return old(*args,**kwargs)
    sim.step=measured
    try:
        with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],record_shapes=False,with_stack=False) as prof:
            with record_function("torch_trace_control"):
                torch.ones(32,device="cuda").mul_(3)
                torch.cuda.synchronize()
            loop.step({"mode":"train","actions":actions,"capture_every_action":False})
    finally:
        sim.step=old
    prof.export_chrome_trace(str(folder/"short-physics-trace.json"))

def run(loop, tape, spec, box):
    if spec["num_envs"]!=32: return
    # All probes follow the timed window and use the original five-action controller.
    if spec["steps"]==100:
        try:
            cuda_timeline(loop,tape[:,100:103],box)
        except Exception as err:
            (box/"cuda-profile-error.txt").write_text(f"{type(err).__name__}: {err}")
    parser,paired,samples,cache=measure_bbox(loop)
    original=parser.is_A_on_B_bottom
    parser.is_A_on_B_bottom=paired
    offset=spec["steps"] if spec["steps"]<390 else 390
    try:
        loop.step({"mode":"train","actions":tape[:,offset:offset+9],"capture_every_action":False})
    finally:
        parser.is_A_on_B_bottom=original
    (box/"bbox-pairs.json").write_text(json.dumps({**samples,"static_shapes":len(cache)}))
