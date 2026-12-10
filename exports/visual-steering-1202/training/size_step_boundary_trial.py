"""Profile and compare a saved 256-row AdamW update in one isolated dual-GPU session."""
import json
from pathlib import Path
from statistics import median
from types import MethodType, SimpleNamespace
import time

from omegaconf import OmegaConf, open_dict

FLAGS = {"skip_prefix": "size_action_loss_only", "defer_loss": "size_defer_loss_read",
         "cache_zero": "size_cache_norm_zero"}
VARIANTS = (*FLAGS, "save_mlp")
MLP_LAYERS = (4, 10)


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def apply(actor, enabled):
    with open_dict(actor):
        for tag, flag in FLAGS.items():
            actor[flag] = tag in enabled
        actor.size_saved_mlp_layers = list(MLP_LAYERS) if "save_mlp" in enabled else []


def select(root, tag, controls, cases, warm_updates):
    from size_vision_trial import verify
    def read(name):
        return [json.loads((root / name / f"rank-{rank}.json").read_bytes()) for rank in (0, 1)]
    delta, diffs, peaks, steps = [], [], [], []
    for base, case in zip(controls, cases):
        ref, test = read(base), read(case)
        diffs.extend(verify({"baseline":ref,"cached":test}, warm_updates, 256))
        def avg(rows):
            paired = [max(v) for v in zip(rows[0]["seconds"], rows[1]["seconds"], strict=True)]
            return sum(paired)/len(paired)
        a, b = avg(ref), avg(test)
        steps.append([a,b])
        delta.append(1-b/a)
        peaks.append(max(r["allocated_gib"] for r in test)-max(r["allocated_gib"] for r in ref))
    gain = 1-sum(b for a,b in steps)/sum(a for a,b in steps)
    return dict(name=tag, differences=diffs, step_seconds=steps, savings=delta,
                gain=gain, extra_gib=peaks, accepted=not diffs and min(delta)>0 and gain>.01)


def measure(worker, args):
    import torch
    import torch.distributed as dist
    from size_batch32_probe import disk_batch, run_update
    from size_input_operator_trace import linear_times
    from size_vision_probe import measure as one_case
    from upstream.openpi.models_pytorch.gemma_pytorch import PaliGemmaWithExpertModel

    root, shared = Path(args.output), Path(args.shared)
    tower = worker.model.module.paligemma_with_expert
    native = tower.forward
    rank = worker._rank
    if not (worker.cfg.actor.prompt_length==256 and worker.frame_features.shared is not None
            and Path(args.checkpoint, "size_complete.json").is_file()):
        raise ValueError("Expected the saved 256-row job and its complete shared feature cache")

    def run(name, flags):
        path=root/name
        path.mkdir(exist_ok=True)
        apply(worker.cfg.actor, flags)
        # The FSDP strategy can own a separate OmegaConf view.
        with open_dict(worker._strategy.cfg):
            worker._strategy.cfg.size_cache_norm_zero = "cache_zero" in flags
        tower.forward = MethodType(PaliGemmaWithExpertModel.forward,tower) if "skip_prefix" in flags else native
        tower.size_action_loss_only = "skip_prefix" in flags
        tower.size_share_joint_angles = bool(worker.cfg.actor.get("size_share_joint_angles", False))
        warm_before=worker.frame_features.warm_batches
        probe=OmegaConf.create(OmegaConf.to_container(args, resolve=True))
        probe.output=str(path)
        one_case(worker, probe)
        file=path/f"rank-{rank}.json"
        row=json.loads(file.read_bytes())
        row["cache"]["warm_batches"]-=warm_before
        write(file,row)
        dist.barrier()
        if rank==0:
            write(root/"progress.json",dict(case=name,at=time.time()))

    # Forward and reverse order bracket differences in GPU clocks and shared-server load.
    order=("control",*VARIANTS)
    for wave, names in enumerate([order,tuple(reversed(order))]):
        for tag in names:
            run(f"{wave}-{tag}", () if tag=="control" else (tag,))
    controls=["0-control","1-control"]
    warm=4+args.warmup+args.steps
    results={tag:select(root,tag,controls,[f"0-{tag}",f"1-{tag}"],warm) for tag in VARIANTS}
    passed=[tag for tag in VARIANTS if results[tag]["accepted"]]
    if len(passed)>1:
        for wave in (0,1):
            run(f"{wave}-combined",passed)
        results["combined"]=select(root,"combined",controls,["0-combined","1-combined"],warm)
    choices=[(v["gain"],passed if k=="combined" else [k]) for k,v in results.items() if v["accepted"]]
    selected=max(choices,key=lambda item:item[0])[1] if choices else []
    # Capture module time apart from throughput. Repeated forwards in backward are tagged explicitly.
    batch=disk_batch(worker,shared/f"batch-0-rank-{rank}.pt",with_keys=True)
    profile={}
    tower.forward=native
    tower.size_action_loss_only=False
    for tag in ("control","save_mlp"):
        apply(worker.cfg.actor,() if tag=="control" else (tag,))
        profile[tag]=linear_times(worker,lambda:run_update(worker,batch,31))
    write(root/f"profile-{rank}.json",profile)
    dist.barrier()
    if rank==0:
        write(root/"results.json",dict(enabled=selected,cases=results,controls=controls,
            checkpoint=Path(args.checkpoint).name,warmup=args.warmup,timed=args.steps,rows=256))
    return {"rank":rank,"variants":len(results)}


def configure(config, job):
    request=job/"step-trial-request.json"
    choice=job/"early-step-choice.json"
    if request.is_file():
        from size_batch32_trial import launch
        spec=json.loads(request.read_bytes())
        checkpoint=job/"checkpoints"/f"global_step_{spec['step']}"
        root=job/"step-trials"/f"boundary-{spec['step']}"
        (root/"shared").mkdir(parents=True,exist_ok=True)
        request.replace(root/"request.json")
        result={"enabled":[]}
        try:
            cfg=OmegaConf.create(OmegaConf.to_container(config,resolve=True))
            cfg.actor.size_vision_trial_keys=True
            args=SimpleNamespace(checkpoint=checkpoint,output=root,warmup=2,steps=9,profile=False,prompt_length=None)
            case,failure=launch(args,cfg,len(cfg.actor.size_retained_layers),16,layers=list(cfg.actor.size_retained_layers),
                                case_name="paired",probe_kind="boundary-step")
            if failure:
                raise RuntimeError(str(failure))
            result=json.loads((case/"results.json").read_bytes())
        except Exception as exc:
            result["error"]=str(exc)
        write(choice,dict(**result,report=str(root/"paired")))
    if choice.exists():
        apply(config.actor,json.loads(choice.read_bytes())["enabled"])
