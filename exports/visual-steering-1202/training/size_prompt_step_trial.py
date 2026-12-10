"""Benchmark 256-row Muon variants against the native update before the first formal step."""
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
import time

from omegaconf import OmegaConf, open_dict
from size_step_boundary_trial import select, write

# All listed MLPs are in layers whose full activations would otherwise be recomputed.
CASES = {
    "native": ((), False, 0),
    "retain2": ((4, 10), False, 0),
    "skip4": ((1, 4, 10, 13), True, 0),
    "skip6": ((1, 4, 7, 10, 13, 16), True, 0),
    "skip8": ((0, 1, 4, 6, 7, 10, 13, 16), True, 0),
    "tail4": ((1, 4, 10, 13), True, 50),
}


def set_case(actor, name):
    layers, skip_prefix, rows = CASES[name]
    with open_dict(actor):
        actor.size_saved_mlp_layers = list(layers)
        actor.size_action_loss_only = skip_prefix
        actor.size_final_action_queries = rows


def measure(worker, probe):
    from contextlib import ExitStack
    from unittest.mock import patch
    import torch
    import torch.distributed as dist
    from size_batch32_probe import disk_batch, run_update
    from size_input_operator_trace import linear_times
    from size_vision_probe import measure as measure_case
    from upstream.openpi.models_pytorch.gemma_pytorch import PaliGemmaWithExpertModel

    root = Path(probe.output)
    rank = worker._rank
    cabinet=bool(worker.cfg.actor.get("size_cabinet_profile",False))
    recipe="cspd-adamw" if cabinet else "cspd-muon"
    if (worker.cfg.actor.size_prompt_recipe != recipe or worker.cfg.actor.prompt_length != 256
            or not cabinet and worker.frame_features.shared is None or worker.cfg.actor.model.openpi.action_chunk != 50):
        raise ValueError("Unexpected recipe or visual cache for the 256-row comparison")
    initial = root / "initial"
    (initial / "actor").mkdir(parents=True, exist_ok=True)
    worker.save_checkpoint(str(initial / "actor"), 0)
    tower = worker.model.module.paligemma_with_expert
    native_forward = tower.forward
    reference_grads = {}
    memory = {}
    device_free = {}
    timings = {}
    def run_case(wave, name):
        # Discard idle blocks from the previous variant before its successor warms up.
        torch.cuda.empty_cache()
        set_case(worker.cfg.actor, name)
        _, skip, rows = CASES[name]
        tower.forward = MethodType(PaliGemmaWithExpertModel.forward, tower) if skip else native_forward
        tower.size_action_loss_only = skip
        tower.size_final_action_queries = rows
        tower.size_share_joint_angles = bool(worker.cfg.actor.get("size_share_joint_angles", False))
        folder = root / f"{wave}-{name}"
        folder.mkdir(exist_ok=True)
        args = OmegaConf.create(OmegaConf.to_container(probe, resolve=True))
        args.output, args.checkpoint = str(folder), str(initial)
        old = worker.frame_features.warm_batches
        oldstep = worker.optimizer_step
        grad_diffs = []
        def inspect():
            if len(grad_diffs) < 2:
                ident = (wave, len(grad_diffs))
                chunks = [p.grad.detach().reshape(-1).float().cpu() for p in worker.model.parameters()
                          if p.requires_grad and p.grad is not None]
                current = torch.cat(chunks) if chunks else torch.empty(0)
                if name == "native" or ident not in reference_grads:
                    reference_grads[ident] = current
                ref = reference_grads[ident]
                diff = current.double()-ref.double()
                grad_diffs.append(dict(sq=float(diff.dot(diff)), ref_sq=float(ref.double().square().sum())))
            return oldstep()
        with patch.object(worker,"optimizer_step",new=inspect):
            measure_case(worker, args)
        path = folder / f"rank-{rank}.json"
        row = json.loads(path.read_bytes())
        row["cache"]["warm_batches"] -= old
        row["grad_diffs"] = grad_diffs
        free, total = torch.cuda.mem_get_info()
        # Exclude other CUDA users and the measured PyTorch peak; include reusable allocator blocks.
        row["headroom_gib"] = (free + torch.cuda.memory_reserved())/2**30 - row["allocated_gib"]
        row["driver_free_gib"] = (free + torch.cuda.memory_reserved() - torch.cuda.max_memory_reserved()) / 2**30
        write(path,row)
        dist.barrier()
        both = [json.loads((folder / f"rank-{i}.json").read_bytes()) for i in (0, 1)]
        memory[name] = min(r["headroom_gib"] for r in both)
        free = min(r["driver_free_gib"] for r in both)
        device_free[name] = min(device_free.get(name, free), free)
        timings[name] = sum(max(x) for x in zip(*(r["seconds"] for r in both)))/len(both[0]["seconds"])
        if rank == 0:
            write(root/"progress.json",dict(case=folder.name, time=time.time(), seconds=timings[name]))
    tested = []
    for name in (("native","skip8") if cabinet else CASES):
        # Adding two more projected layers takes 2.39 GiB in these fixed B32 shapes.
        if name == "skip6" and (memory["skip4"] < 4.5 or device_free["skip4"] < 2.5):
            continue
        if name == "skip8" and not cabinet and ("skip6" not in tested or memory["skip6"] < 4.5
                                or device_free["skip6"] < 2.5
                                or timings["skip6"] >= timings["skip4"]):
            continue
        run_case(0,name)
        tested.append(name)
    # Use the same per-wave reference for exact gradient-distance diagnostics in reverse order.
    for idx in range(2):
        reference_grads[(1,idx)] = reference_grads[(0,idx)]
    for name in reversed(tested):
        run_case(1,name)
    warm = 4 + probe.warmup + probe.steps
    cases = {n:select(root,n,["0-native","1-native"],[f"0-{n}",f"1-{n}"],warm)
             for n in tested if n != "native"}
    for n,item in cases.items():
        item["headroom_gib"]=memory[n]
        item["device_free_gib"]=device_free[n]
        gradients=[json.loads((root/f"0-{n}"/f"rank-{i}.json").read_bytes())["grad_diffs"] for i in (0,1)]
        item["gradient_relative_l2"]=[(sum(p[j]["sq"] for p in gradients)/max(sum(p[j]["ref_sq"] for p in gradients),1e-300))**.5 for j in (0,1)]
    best = "native"
    for n,item in cases.items():
        if item["accepted"] and max(item["gradient_relative_l2"])==0 and device_free[n]>2 and (best=="native" or item["gain"]-cases[best]["gain"]>.005):
            best=n

    # Measure whole GPU phases independently of the throughput comparison.
    batch = disk_batch(worker, Path(probe.shared)/f"batch-0-rank-{rank}.pt", with_keys=True)
    profile={}
    for n in dict.fromkeys(["native",best]):
        set_case(worker.cfg.actor,n)
        _,skip,rows=CASES[n]
        tower.forward=MethodType(PaliGemmaWithExpertModel.forward,tower) if skip else native_forward
        tower.size_action_loss_only, tower.size_final_action_queries=skip, rows
        spans={"forward":[],"backward":[],"optimizer":[]}
        def timed(fn, tag):
            def call(*a,**kw):
                start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start.record()
                try:return fn(*a,**kw)
                finally:
                    end.record()
                    spans[tag].append((start,end))
            return call
        with ExitStack() as hooks:
            for obj,attr,tag in ((worker,"get_train_model_output","forward"),(torch.autograd,"backward","backward"),(worker,"optimizer_step","optimizer")):
                hooks.enter_context(patch.object(obj,attr,new=timed(getattr(obj,attr),tag)))
            for step in (31,32,33):run_update(worker,batch,step)
        torch.cuda.synchronize()
        profile[n]={"phase_ms":{tag:sum(s.elapsed_time(e) for s,e in vals)/3 for tag,vals in spans.items()},
                    "linear":linear_times(worker,lambda:run_update(worker,batch,34))}
        if n == "native":
            from size_gate_timing import measure_gate
            try:
                profile[n]["gate_ms"] = measure_gate(worker, lambda:run_update(worker,batch,35))
            except AttributeError as exc:
                profile[n]["gate_unavailable"] = str(exc)
    write(root/f"profile-{rank}.json",profile)
    dist.barrier()
    if rank==0:
        write(root/"results.json",dict(winner=best,cases=cases,tested=tested,memory=memory,
                                        warmup=probe.warmup,steps=probe.steps,completed=time.time()))
    return {"rank":rank,"winner":best}


def configure(config, job):
    if job.name != "prompt-task-256-cspd-muon" and not config.actor.get("size_cabinet_profile",False):
        return
    choice = job/"prompt-step-choice.json"
    if not choice.is_file():
        from size_batch32_trial import launch
        root = job/"step-trials"/str(time.time_ns())
        (root/"shared").mkdir(parents=True)
        result={"winner":"native"}
        try:
            cfg = OmegaConf.create(OmegaConf.to_container(config,resolve=True))
            cfg.actor.size_vision_trial_keys = True
            args=SimpleNamespace(checkpoint=None,output=root,warmup=3,steps=12,profile=False,prompt_length=None)
            layers=list(cfg.actor.size_retained_layers)
            case,failure=launch(args,cfg,len(layers),16,layers=layers,case_name="paired",probe_kind="muon-layers")
            if failure:raise RuntimeError(str(failure))
            result=json.loads((case/"results.json").read_bytes())
        except Exception as exc:
            result["error"]=str(exc)
        write(root/"comparison.json",result)
        write(choice,dict(winner=result["winner"],report=str(root/"comparison.json")))
    saved=json.loads(choice.read_bytes())
    # Read a decision written by the previous, two-case version as well.
    best=saved.get("winner", "retain2" if "size_saved_mlp_layers" in saved.get("enabled",[]) else "native")
    set_case(config.actor,best)
    result_file = Path(__file__).resolve().parents[1]/"public/size-sort-gate-update.json"
    if job.name == "prompt-task-256-cspd-muon" and best == "skip8" and result_file.is_file():
        decision = json.loads(result_file.read_bytes())
        if decision["winner"] == "pair" and decision["cases"]["pair"]["accepted"]:
            with open_dict(config.actor):
                config.actor.size_sort_gate = "pair"
