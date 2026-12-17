"""Drawer experiments on the same two-card policy as sorting. One stage depends on the previous scores."""
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from omegaconf import OmegaConf, open_dict

import size_experiment_queue as q
from cabinet_experiment import TASK, JOB, DIR, BANK, read, save
B=q.B
TR=B/"training"
sys.path[:0]=[str(TR),str(B/"inference"),str(B/"rlinf")]
from size_pools import raw_manifest, raw_root
from size_slot3_jobs import apply_layout
from cabinet_slots import PHASES
ROOT=q.STATE/"cabinet-priority"
FAST=JOB.parent
ORDER=("final","best","early")
STEPS={1:50000,2:30000,3:30000}
TEMPLATES={1:"prompt-task-256-cspd-adamw",2:"slot2-large-256-adamw",3:"slot3-small-256-adamw"}
EXPECTED={1:1.025,2:1.212,3:1.512}


def make_cfg(slot,phase,parent):
    job=JOB if slot==1 else FAST/f"slot{slot}-{phase}-256-adamw"
    job.mkdir(parents=True,exist_ok=True)
    launches=q.OUT/"training"/TEMPLATES[slot]/"launches"
    src=sorted(launches.glob("*/size_ranking.yaml"))[-1]
    cfg=OmegaConf.load(src)
    revision=slot==2 and phase in ("placement75","retry75","prevent75")
    regrasp=slot==2 and (revision or phase in ("regrasp","recenter"))
    if regrasp:
        folder=ROOT/"iteration75"/phase if revision else ROOT/(phase+"-v1")
        pool=read(folder/"manifest.json")
        assert set(pool)=={"raw","critical","recovery"} and pool["recovery"]
    elif slot==1:
        pool=raw_manifest(TASK)
    else:
        views=read(ROOT/"windows.json")[phase]
        pool={"raw":views["raw"]} if slot==2 else views
    path=job/"windows.json"
    if path.exists() and read(path)!=pool:raise ValueError("Existing drawer windows changed")
    save(path,pool)
    cfg.runner.logger.log_path=str(job.parent)
    cfg.runner.logger.experiment_name=job.name
    cfg.runner.resume_dir=None
    cfg.runner.max_steps=STEPS[slot]
    cfg.runner.save_interval=100 if slot==1 else 500
    # An extension continues on the floor of the original cosine schedule.
    cfg.actor.optim.total_training_steps=40000 if slot==1 else (30000 if regrasp and not revision else STEPS[slot])
    if revision and STEPS[slot]==40000:
        # Resume the same cosine schedule, including its original floor.
        cfg.actor.optim.total_training_steps=read(ROOT/'iteration75/request.json')['steps'][phase]
    cfg.actor.frozen_prompt=str(parent/"size_prompt.pt") if parent else None
    with open_dict(cfg.actor):
        cfg.actor.size_initial_guide_from_task=bool(parent)
        if revision and phase!="prevent75":
            prev,step=("recenter",44500) if phase=="placement75" else ("regrasp",46500)
            prior=FAST/f"slot2-{prev}-256-adamw/checkpoints/global_step_{step}/size_prompt.pt"
            assert prior.is_file()
            cfg.actor.size_initial_guide_from_task=str(prior)
        cfg.actor.pop("size_profile_update",None)
        # A sorting cache hash cannot identify a drawer frame. The new key is
        # built by source_identity + the actual frozen tower for each view.
        cfg.actor.pop("size_shared_vision_key",None)
        cfg.actor.size_shared_vision=True
        if slot>1:
            policy=read(q.STATE/f"slot{slot}-training/performance-policy.json")
            apply_layout(cfg,policy)
        trial=ROOT/f"slot{slot}-qualification.json"
        if slot>1 and not trial.exists():
            # The preview is only a choice of kernels. Its parent and optimizer
            # never cross into training. True parents are rechecked by qualify().
            preview=ROOT/"preview43"/trial.name
            if preview.exists():
                profile=read(preview)
                assert profile["slot"]==slot and profile["exact"]
                assert set(profile["installed"])=={"size_slot2_attention_mode"}
                trial=preview
        if trial.exists():
            for k,v in read(trial)["installed"].items():cfg.actor[k]=v
    with open_dict(cfg.data):
        cfg.data.train_data_paths=str(raw_root(TASK))
        cfg.data.size_task=TASK
        cfg.data.size_guided=slot==3
        cfg.data.size_phase_clip=slot>1
        cfg.data.size_manifest=str(path)
    if slot==2:
        chosen=ROOT/"slot2-regrasp-speed.json"
        if chosen.exists():
            result=read(chosen)
            if result["base"]==cfg.actor.size_slot2_attention_mode and result["verified"]:
                cfg.actor.size_slot2_attention_mode=result["mode"]
    a=cfg.actor
    assert a.micro_batch_size==16 and a.global_batch_size==32 and a.prompt_length==256
    assert a.optim.lr==.01 and a.optim.min_lr==.001 and a.size_prompt_recipe=="cspd-adamw"
    assert a.size_shared_vision and a.size_vision_cache_gib and not a.model.openpi.sft_image_augmentation
    assert all((len(rs)==50 or (regrasp and key=="recovery")) and
               all(Path(r["root"]).resolve().is_relative_to("/data") for r in rs) for key,rs in pool.items())
    recipe=dict(slot=slot,phase=phase,source=str(src),steps=STEPS[slot],manifest=path.name,
                parent=str(parent) if parent else None,optim="AdamW",lr=[.01,.001],decay=a.optim.total_training_steps,
                batch=32,micro=a.micro_batch_size,rows=256,save_every=cfg.runner.save_interval,
                frames={k:sum(j-i for r in rs for i,j in r["spans"]) for k,rs in pool.items()},
                performance={k:OmegaConf.to_container(v) if OmegaConf.is_config(v) else v for k,v in a.items() if k.startswith("size_")})
    if regrasp:recipe["draw"]={"raw":1,"critical":2,"recovery":3}
    recipe_path=job/"recipe.json"
    # The original single-slot manifest predates parent selection and has no parent.
    if recipe_path.exists() and read(recipe_path).get("parent")!=recipe["parent"]:
        raise ValueError("Parent changed after training selection")
    save(recipe_path,recipe)
    return job,cfg


def precompute(slot,cfg):
    """Only at the first use of a new view. Reuse the standard sequential B32 builder."""
    import copy
    from size_batch32_trial import launch
    if slot==2:return
    view="raw" if slot==1 else "marked"
    report=ROOT/f"warm-{view}.json"
    if report.exists():return
    out=ROOT/f"warm-{view}"/str(time.time_ns())
    (out/"shared").mkdir(parents=True)
    # A one-slot forward is enough to fill the common frozen encoder bank.
    # The marked and raw roots get separate identities even on the same frame.
    build=copy.deepcopy(cfg)
    if slot==3:
        # The initial single-slot dry run predates shared images and task IDs.
        # Use the current frozen tower and dataset settings, with no trainable parent.
        with open_dict(build.actor):
            build.actor.frozen_prompt=None
            build.actor.size_initial_guide_from_task=False
            build.actor.size_slot2_attention_mode=None
            build.actor.pop("size_shared_vision_key",None)
        build.data.size_guided=False
        build.data.size_phase_clip=False
        manifest=out/"marked.json"
        save(manifest,{"marked":read(Path(cfg.data.size_manifest))["marked"]})
        build.data.size_manifest=str(manifest)
        assert build.actor.size_shared_vision and build.data.size_task==TASK
    args=SimpleNamespace(output=out,checkpoint=None,prompt_length=None,warmup=2,steps=6,profile=False)
    layers=list(build.actor.size_retained_layers)
    q.status("cabinet_precompute",pool=view,target=13460,directory=str(out))
    case,err=launch(args,build,len(layers),16,layers=layers,case_name=view,probe_kind="shared-vision-build")
    if err:raise RuntimeError(f"Cabinet precompute {view}: {err}")
    ranks=[read(case/f"rank-{i}.json")for i in range(2)]
    assert ranks[0]["bank"]==ranks[1]["bank"] and all(r["frames"]==13460 for r in ranks)
    save(report,dict(view=view,bank=ranks[0]["bank"],ranks=ranks))


def qualify(slot,phase,job,cfg):
    from cabinet_speed import qualify as compare
    compare(slot,phase,job,cfg,ROOT,q.status)


def speed(job,slot,start,run):
    """Take infrequent non-blocking samples from the existing progress log."""
    import re
    log=run/"driver.log"
    with log.open("rb") as f:
        f.seek(max(0,log.stat().st_size-1024*1024))
        text=f.read().decode(errors="replace")
    times=re.findall(r"(\d+)/\d+[^\r\n]*?time/step=([0-9.]+)",text)
    # The terminal repaints a step more than once, especially near a save.
    distinct={int(n):float(v) for n,v in times if float(v)>0 and int(n)>0}
    if not distinct:return
    tail=list(distinct.values())[-100:]
    secs=statistics.median(tail)
    cards=subprocess.run(["nvidia-smi","-i","5,6","--query-gpu=index,memory.used,utilization.gpu",
                           "--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=8)
    from cabinet_gpu_metrics import observe
    gpu_readings,sources=observe(cards.stdout.splitlines())
    cache=[read(f) for f in job.glob("vision-cache-rank-*.json")]
    row=dict(time=time.time(),step=max(distinct),samples=len(tail),run_seconds=time.time()-start,
             median_step_s=secs,windows_per_s=32/secs,reference_s=EXPECTED[slot],
             delta_percent=round(100*(secs/EXPECTED[slot]-1),1),gpu_mib_util=gpu_readings,vision=cache,
             gpu_board_raw=cards.stdout.splitlines(),gpu_sources=sources)
    row["hot_batch_ratio"]=[r["warm_batches"]/max(1,r["batches"]) for r in cache]
    row["free_fast_gib"]=round(__import__("shutil").disk_usage(job).free/2**30,2)
    row["speed_vs_reference"]=round(EXPECTED[slot]/secs,3)
    save(ROOT/(job.name+"-latest-speed.json"),row)
    with (job/"performance.jsonl").open("a") as f:f.write(json.dumps(row)+"\n")


def active_driver(run,target):
    """Identify the existing trainer before reattaching the CPU controller."""
    d=read(run/"driver-identity.json")
    proc=Path("/proc")/str(d["pid"])
    if not proc.exists():return None
    cmd=(proc/"cmdline").read_bytes().split(b"\0")
    if (d["uid"]!=proc.stat().st_uid or d["uid"]!=os.getuid() or
        d["start"]!=int((proc/"stat").read_text().rsplit(")",1)[1].split()[19]) or
        d["steps"]!=target or d["namespace"]!="VisualSteeringSftCabinet" or
        d["physical_gpus"]!=[5,6] or os.fsencode(TR/"acceptance_driver.py") not in cmd or
        os.fsencode(run) not in cmd):return None
    return d["pid"]


def follow_training(job,slot,phase,last):
    run=max(job.glob("launches/*/driver-identity.json"),default=None)
    if run is None:return
    run=run.parent
    pid=active_driver(run,STEPS[slot])
    if not pid:return
    start=(run/"driver-identity.json").stat().st_mtime
    q.status("cabinet_training",task=TASK,slot=slot,phase=phase,target=STEPS[slot],
             directory=str(job),attached_driver=pid)
    print("Continuing existing drawer trainer",pid,str(run),flush=True)
    while True:
        try:speed(job,slot,start,run)
        except Exception as exc:print("Performance sampling",repr(exc),flush=True)
        time.sleep(90)
        try:
            if active_driver(run,STEPS[slot])!=pid:break
        except ProcessLookupError:break
        except FileNotFoundError:break
    if not (last/"size_complete.json").is_file():raise RuntimeError(f"Check {run}/driver.log")


def train(slot,phase,parent):
    job,cfg=make_cfg(slot,phase,parent)
    last=job/"checkpoints"/f"global_step_{STEPS[slot]}"
    if not (last/"size_complete.json").is_file():
        follow_training(job,slot,phase,last)
    if not (last/"size_complete.json").is_file():
        precompute(slot,cfg)
        qualify(slot,phase,job,cfg)
        job,cfg=make_cfg(slot,phase,parent)
        run=job/"launches"/str(time.time_ns())
        run.mkdir(parents=True)
        OmegaConf.save(cfg,run/"size_ranking.yaml")
        q.status("cabinet_training",task=TASK,slot=slot,phase=phase,target=STEPS[slot],directory=str(job))
        env=dict(os.environ,PYTHONPATH=os.pathsep.join((str(TR),str(B/"rlinf"),os.environ.get("PYTHONPATH",""))),
                 JAX_PLATFORMS="cpu",XLA_PYTHON_CLIENT_PREALLOCATE="false",RLINF_CODE_WORKING_DIR=str(B/"rlinf"),
                 RLINF_PATH_ENV_MERGE_MODE="override")
        start=time.time()
        cmd=[q.PY,"-uB",str(TR/"acceptance_driver.py"),"--config-dir",str(run),"--config-name","size_ranking",
             "--runtime",str(B/"rlinf"),"--receipt-dir",str(run),"--namespace","VisualSteeringSftCabinet"]
        with (run/"driver.log").open("ab") as f:
            proc=subprocess.Popen(cmd,env=env,cwd=B,stdout=f,stderr=subprocess.STDOUT)
            while proc.poll() is None:
                try:proc.wait(timeout=90)
                except subprocess.TimeoutExpired:pass
                try:speed(job,slot,start,run)
                except Exception as exc:print("Performance sampling",repr(exc),flush=True)
            if proc.returncode:raise RuntimeError(f"Check {run}/driver.log")
    assert (last/"size_complete.json").exists()
    selection=job/"selected-by-loss.json"
    if not selection.exists() or read(selection)["candidates"][-1]["step"]!=STEPS[slot]:
        q.select_by_loss(job,STEPS[slot])
    candidates=read(selection)["candidates"]
    if phase in ("regrasp","recenter") and STEPS[slot]>30000:
        candidates=[c for c in candidates if c["step"]>30000]
    if phase in ('placement75','retry75','prevent75') and STEPS[slot]==40000:
        original=read(ROOT/'iteration75/request.json')['steps'][phase]
        candidates=[c for c in candidates if c['step']>original]
    return choose(candidates,STEPS[slot],parent,slot)


def choose(candidates,end,parent,slot):
    import torch
    available={c["step"]:c for c in candidates if (Path(c["checkpoint"])/"size_prompt.pt").is_file()}
    other=set(available)-{end}
    best=min(other,key=lambda s:(available[s]["mean_loss_500"],s))
    early=min(other-{best},key=lambda s:(abs(s-.9*end),s))
    chosen={}
    for role,step in zip(ORDER,(end,best,early)):
        path=Path(available[step]["checkpoint"])
        assert path.resolve().is_relative_to("/data") and read(path/"size_complete.json")["step"]==step
        data=torch.load(path/"size_prompt.pt",map_location="cpu",weights_only=True)
        assert data["order"]==["mark","guide","task"][-slot:]
        if parent:
            frozen=torch.load(parent/"size_prompt.pt",map_location="cpu",weights_only=True)
            for key in frozen["order"]:
                for side in ("vision","action"):assert torch.equal(data[key][side],frozen[key][side])
        chosen[role]=path
    return chosen


def bank_path(slot,role,parents,children):
    key=FAST/f"slot{slot}-{role}"
    tables={"task":dict(checkpoint=str(parents["task"]),table="task")}
    for name in PHASES:
        source=children[name][role] if slot==2 else parents[name]
        tables["subtask_"+name]=dict(checkpoint=str(source),table="guide")
        if slot==3:tables["mark_"+name]=dict(checkpoint=str(children[name][role]),table="mark")
    spec=dict(base_model=str(q.BASE),tables=tables,scheduler=f"cabinet-v1-slot{slot}")
    if (key/"size_slots.json").exists() and read(key/"size_slots.json")!=spec:raise ValueError(key)
    save(key/"size_slots.json",spec)
    return key


def evaluate(bank,key,weight):
    name=key+q.CABINET_PROTOCOL
    result=q.evaluate(name,weight,"A","formal")
    root=q.EVALUATION/name/"formal/A"
    wins=0
    for seed in bank["seeds"]:
        d=root/f"seed-{seed}"
        init=read(d/"initial.json");score=read(d/"result.json")
        assert init["seed"]==score["seed"]==seed and init["task"]==TASK and init["limit"]==700
        assert init["checkpoint"]==str(weight) and score["language_protocol"]==bank["sha256"]
        assert init["goal"]==bank["by_seed"][str(seed)]["text"]
        wins+=score["native_success"]
    assert result["n"]==192 and wins==result["success"]
    receipt=dict(name=key,weight=str(weight),n=192,success=wins)
    from cabinet_replay import verify
    receipt["audit"]=verify(root,bank)
    return receipt


def main():
    trial=q.STATE/"sim-261214/accel74"
    if (trial/"once.json").is_file() and (ROOT/"controlled-73/complete.json").is_file():
        q.status("simulator_replay", cases=["TE","TG"], directory=str(trial), cards=[5,6])
        with (trial/"run.log").open("ab") as log:
            result=subprocess.run([sys.executable,"-uB",str(trial/"src/sim_warm74.py"),"run"],
                                  cwd=B, stdout=log, stderr=subprocess.STDOUT)
        save(trial/"returned.json",dict(code=result.returncode, time=time.time()))
    probe=q.STATE/"sim-261214/accel75"
    if (probe/"once.json").is_file() and (ROOT/"controlled-73/complete.json").is_file():
        q.status("simulator_replay", cases=["static-background","paired-inputs"], directory=str(probe), cards=[5,6])
        with (probe/"run.log").open("ab") as log:
            result=subprocess.run([q.PY,"-uB",str(q.OPS/"sim_follow75.py"),"run"],
                                  cwd=B, stdout=log, stderr=subprocess.STDOUT)
        save(probe/"exit.json",dict(code=result.returncode, time=time.time()))
    iteration=ROOT/"iteration75"
    if (iteration/"request.json").is_file() and not (iteration/"complete.json").exists():
        with (iteration/"queue.log").open("ab") as log:
            subprocess.run([q.PY,"-uB",str(q.OPS/"cabinet_iteration75.py"),"run"],
                           cwd=B, stdout=log, stderr=subprocess.STDOUT, check=True)
    if (q.STATE/"sim-261214/request.json").is_file():
        from sim_trial_queue import after_regrasp
        after_regrasp(q,ROOT)
    bank=read(BANK)
    scores=[evaluate(bank,"cabinet-base",q.BASE)]
    save(DIR/"results.json",dict(protocol=bank["sha256"],rows=scores))
    parents={}
    for slot in (1,2,3):
        children={}
        for phase in (("task",) if slot==1 else PHASES):
            parent=None if slot==1 else parents["task" if slot==2 else phase]
            children[phase]=train(slot,phase,parent)
        candidates={}
        for role in ORDER:
            weight=children["task"][role] if slot==1 else bank_path(slot,role,parents,children)
            receipt=evaluate(bank,f"cabinet-slot{slot}-{role}",weight)
            scores.append(receipt);candidates[role]=receipt["success"]
            save(DIR/"results.json",dict(protocol=bank["sha256"],rows=scores))
        pick=max(ORDER,key=candidates.get)
        parents.update({phase:paths[pick] for phase,paths in children.items()})
        save(ROOT/f"slot{slot}-selected.json",dict(role=pick,success=candidates,parents={k:str(v) for k,v in parents.items()}))
    save(ROOT/"complete.json",dict(rows=scores))

if __name__=="__main__":main()
