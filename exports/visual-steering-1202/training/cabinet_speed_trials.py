"""Replay the current B32 two-slot job on 5/6. Keep trials separate from training."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from omegaconf import OmegaConf, open_dict
from cabinet_fastpath import BASE, SAVES
from size_batch32_trial import launch, summarize
from size_slot2_hotspots import HITS


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    buf=path.with_suffix(".next")
    buf.write_text(json.dumps(value,indent=2))
    buf.replace(path)


def tested(hits, extras):
    keys={"bwd":"merged_backward","fwd":"merged_forward","recast":"rebuild",
          "gpu6":"replayed","gpu12":"replayed","ram6":"bytes_back","ram12":"bytes_back"}
    return all(hits.get(keys[e],0)>0 for e in extras)


def grid(worker,p,measure):
    rank=worker._rank
    root=Path(p.shared).parent/"results"
    root.mkdir(exist_ok=True,parents=True)
    target=root/"cases.json"
    failed=read(root/"failed.json") if (root/"failed.json").exists() else {}
    rows=read(target) if target.exists() else {}
    assert worker.cfg.actor.size_slot2_attention_mode==BASE
    assert worker.micro_batch_size==16 and p.checkpoint
    # Load the next two real training batches using the same resume offset as the driver.
    if not (Path(p.shared)/f"batch-1-rank-{rank}.pt").exists():
        from size_pools import build_loader
        source=OmegaConf.create(OmegaConf.to_container(worker.cfg,resolve=True))
        source.runner.resume_dir=p.checkpoint
        loader,_=build_loader(source,2,rank)
        worker.data_iter=iter(loader)
    lf=Path(p.output)/"scratch"/f"activation-policy-rank-{rank}.json"

    def run(name, variant=None):
        name=name or "base"
        if name in rows or name in failed:return
        spec=variant if variant is not None else name
        spec="" if spec=="base" else spec
        dest=root/name
        (dest/"scratch").mkdir(parents=True,exist_ok=True)
        if not rank:write(root/"current.json",dict(name=name,variant=spec))
        cfg=OmegaConf.create(OmegaConf.to_container(p,resolve=True))
        cfg.output=str(dest)
        worker.optimizer.zero_grad(set_to_none=True)
        with open_dict(worker.cfg.actor):
            worker.cfg.actor.size_slot2_attention_mode=BASE+("/"+spec if spec else "")
        HITS.clear()
        torch.cuda.empty_cache()
        dist.barrier()
        stats=[]
        update=worker.run_training
        def observe():
            before=torch.cuda.memory_stats()
            loss=update()
            after=torch.cuda.memory_stats()
            stats.append([after[k]-before[k] for k in ("num_alloc_retries","num_sync_all_streams")])
            return loss
        with patch.object(worker,"run_training",new=observe):
            measure(worker,cfg)
        (dest/"scratch"/lf.name).write_bytes(lf.read_bytes())
        write(dest/f"metrics-{rank}.json",dict(hits=dict(HITS),allocator=stats[-cfg.steps:]))
        dist.barrier()
        if rank==0:
            base=root/"base"
            row=summarize(dest,base)
            meta=[read(dest/f"metrics-{i}.json")for i in (0,1)]
            raw=[read(dest/f"rank-{i}.json")for i in (0,1)]
            losses=max(abs(a-b) for i in (0,1) for a,b in zip(raw[i]["checked_losses"],read(base/f"rank-{i}.json")["checked_losses"],strict=True))
            active=all(tested(r['hits'],spec.split(",") if spec else []) for r in meta)
            exact=losses==0 and all(row[k]["max_abs"]==0 and row[k]["ref_nonzero"] and
                row[k]["elements"]==1572864 for k in ("gradient","update"))
            rows[name]=dict(variant=spec,mode=worker.cfg.actor.size_slot2_attention_mode,exact=bool(exact),
                loss=losses,grad=row["gradient"]["max_abs"],delta=row["update"]["max_abs"],
                elements=row["gradient"]["elements"],active=active,s=row["median_update_s"],
                steps=row["elapsed_updates_s"],allocated=row["allocated_gib"],reserved=row["reserved_gib"],
                spare=row["headroom_gib"],retries=[sum(y[0] for y in r["allocator"])for r in meta],
                sync=[sum(y[1] for y in r["allocator"])for r in meta],hits=[r['hits'] for r in meta])
            write(target,rows)
            print("drawer trial",name,exact,active,row["median_update_s"],flush=True)
        dist.barrier()

    def choose(names,n):
        options=[k for k in names if k in rows and rows[k]["exact"] and rows[k]["active"]]
        top=sorted(options,key=lambda k:sum(rows[k]["steps"]))[:n] if rank==0 else []
        value=[top]
        dist.broadcast_object_list(value,src=0)
        return value[0]
    mem=["gpu6","gpu12","ram6","ram12"]
    attn=["fwd","bwd","fwd,bwd"]
    for name in ["base",*mem,*attn,"recast","recast,gpu12","middle"]:
        run(name,"" if name=="middle" else name)
    fast=choose(attn,1)
    if fast:
        for n in choose(mem,2):
            run(fast[0]+","+n)
        run(fast[0]+",recast,gpu12")
    best=choose([n for n in rows if n not in ("base","middle") and not n.startswith("repeat-")],3)
    for name in reversed(best):
        run("repeat-"+name,name)
    run("end","")
    if rank==0:
        write(root/"done.json",dict(finalists=best))
    dist.barrier()
    return {"rank":rank,"tested":True}


def select(root):
    rows=read(root/"cases.json")
    controls=[rows[n] for n in ("base","middle","end")]
    ref=median([s for c in controls for s in c["steps"]])
    assert all(c["exact"] and c["active"] for c in controls)
    candidates={"base":ref}
    for name in read(root/"done.json")["finalists"]:
        if "repeat-"+name not in rows:continue
        tests=[rows[name],rows["repeat-"+name]]
        if all(r["exact"] and r["active"] and r["s"]<ref and not any(r["retries"]) for r in tests):
            times=[s for r in tests for s in r["steps"]]
            if sum(times)/len(times)<sum(sum(c["steps"]) for c in controls)/sum(len(c["steps"])for c in controls):
                candidates[name]=median(times)
    winner=min(candidates,key=candidates.get)
    return dict(base=BASE,verified=True,mode=rows[winner]["mode"],winner=winner,medians=candidates,
                step_reduction=1-candidates[winner]/ref)


def main():
    ap=argparse.ArgumentParser()
    for k in ("job","checkpoint","output"):
        ap.add_argument("--"+k,required=True,type=Path)
    args=ap.parse_args()
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="5,6"
    source=sorted(args.job.glob("launches/*/size_ranking.yaml"))[-1]
    cfg=OmegaConf.load(source)
    assert cfg.actor.size_slot2_attention_mode==BASE and cfg.actor.size_shared_vision
    assert cfg.actor.micro_batch_size==16 and cfg.actor.global_batch_size==32 and cfg.actor.prompt_length==256
    assert cfg.data.size_task=="put_object_cabinet" and str(args.job).endswith("slot2-regrasp-256-adamw")
    assert (args.checkpoint/"size_complete.json").is_file()
    with open_dict(cfg.actor):
        cfg.actor.size_slot2_trial="drawer-speed"
    (args.output/"shared").mkdir(parents=True,exist_ok=True)
    root=args.output/"results"
    opts=SimpleNamespace(output=args.output,checkpoint=args.checkpoint,prompt_length=None,warmup=3,steps=8,profile=False)
    errors={}
    for i in range(5):
        folder=args.output/f"probe-{i}"
        try:
            _,err=launch(opts,cfg,6,16,layers=list(cfg.actor.size_retained_layers),case_name=folder.name)
            if err:raise RuntimeError(str(err))
            break
        except RuntimeError as exc:
            if not (root/"current.json").exists() or not read(folder/"outcome.json").get("cleanup_completed"):raise
            name=read(root/"current.json")["name"]
            if name in ("base","middle","end") or name in errors:raise
            errors[name]=str(exc)[-250:]
            write(root/"failed.json",errors)
    else:raise RuntimeError("No completed two-rank comparison")
    result=select(root)
    result["step"]=read(args.checkpoint/"size_complete.json")["step"]
    write(root/"selection.json",result)
    print("Selected",result,flush=True)


if __name__=="__main__":
    main()
