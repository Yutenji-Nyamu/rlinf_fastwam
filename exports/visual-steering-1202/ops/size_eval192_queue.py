"""Run the reviewed 192 scenes and preserve completed first-panel results."""
import json
from pathlib import Path
import subprocess
from size_training_cohort192 import ensure, BANK
from size_eval192_weights import candidates,payload,checksum
from size_official_cohort import read

READY_ORDER=("base","prompt-task-256-cspd-adamw","action-expert-raw","prompt-task-8","prompt-task-16","prompt-task-32")


def matching_weights(old,model):
    if old.resolve()==model.resolve():return True
    a=old/payload(old);b=model/payload(model)
    return a.samefile(b) or (a.stat().st_size==b.stat().st_size and checksum(a)==checksum(b))


def check_episode(folder,seed,entry,sha,checkpoint,panel=1):
    initial=read(folder/"initial.json")
    result=read(folder/"result.json")
    for record in (initial,result):
        if (record["seed"]!=seed or record["condition"]!="A" or record["goal"]!=entry["text"] or record.get("noise_panel",1)!=panel
                or record["language_protocol"]!=sha):
            raise ValueError(f"Scene or instruction mismatch in {folder}")
    if (Path(initial["checkpoint"]).resolve()!=Path(checkpoint).resolve()
            or (initial["horizon"],initial["denoising_steps"],initial["limit"])!=(50,10,1200)
            or not isinstance(result["native_success"],bool) or result["calls"]<1
            or result["callbacks"]!=0 or result["interventions"]!=0):
        raise ValueError(f"Incorrect model or inference configuration in {folder}")
    for xyz,reference in zip(initial["xyz"],entry["initial_xyz"],strict=True):
        if any(abs(x-y)>.002 for x,y in zip(xyz,reference,strict=True)):
            raise ValueError(f"Initial block pose mismatch in {folder}")
    return result["native_success"]


def register(q,bank,rows):
    for entry in rows:
        name=entry["model"]
        key="base" if name=="base" else f"{name}-step-{entry['step']}"
        entry["label"]=key+q.EXPANDED_PROTOCOL
        out=q.EVALUATION/entry["label"]/"formal/A"
        old=q.EVALUATION/(key+q.TRAIN_TEXT_PROTOCOL)/"formal/A"
        out.mkdir(parents=True,exist_ok=True)
        count=0
        if bank.get("review",{}).get("first96_sha256") and (old/"summary.json").is_file():
            from size_cohort192 import FIRST_SHA
            s=read(old/"summary.json")
            if s["n"]!=96 or s["language_protocol"]!=FIRST_SHA or not matching_weights(Path(s["checkpoint"]),Path(entry["fast"])):
                raise ValueError(f"Previous panel differs from checkpoint {key}")
            for seed in bank["seeds"][:96]:
                source=old/f"seed-{seed}";dest=out/source.name
                check_episode(source,seed,bank["by_seed"][str(seed)],FIRST_SHA,s["checkpoint"])
                if not dest.exists():dest.symlink_to(source,target_is_directory=True)
                elif dest.resolve()!=source.resolve():raise ValueError(f"Previous episode has another destination {dest}")
                count+=1
        entry["inherited"]=count
    return rows


def make_plan(q,bank):
    from size_slot2_jobs import STEPS as subtask_steps
    from size_slot3_jobs import PHASES, REQUEST
    cfg=q.sorting_plan()
    base=dict(model="base",step=None,roles=["base"],source=str(q.BASE),fast=str(q.BASE))
    rows=[base];pending=[]
    for name in (*READY_ORDER,"prompt-task-256-cspd-muon"):
        if name=="base":continue
        target=cfg["training"][name]["steps"];available=candidates(name,target)
        if available:rows.extend(available)
        else:pending.append(dict(model=name,target=target,roles=["final","best","early"]))
    rows=register(q,bank,rows)
    plan=dict(cards=list(q.CARDS),conditions=["A"],seeds=192,sha256=bank["sha256"],instruction_manifest=str(BANK),
              training=cfg["training"],pending_weights=pending,models=rows,data_processing="off_queue",
              subtask_steps=dict(subtask_steps),
              phases=["evaluate trained sorting weights","train slot 2 to each object's target","evaluate three privileged slot-2 banks",*(PHASES if REQUEST.exists() else []),"resume sorting Muon","evaluate three Muon weights",
                      "cabinet base evaluation","cabinet 256 AdamW training","cabinet three evaluations","GRPO"])
    q.save(q.STATE/"eval192-plan.json",plan)
    evaluation={**cfg["evaluation"],"seeds":192,"conditions":["A"],"instruction_manifest":str(BANK),
                "pairs":[dict(model=r["model"],label=r["label"],checkpoint=r["fast"],roles=r["roles"]) for r in rows],
                "pending_weights":pending,"plan":str(q.STATE/"eval192-plan.json")}
    q.save(q.STATE/"sorting-plan.json",{**cfg,"evaluation":evaluation,"expanded_order":plan["phases"]})
    return plan


def score(q,bank,rows,results):
    from size_panel_scores import grouped_scores
    for row in rows:
        result=q.evaluate(row["label"],Path(row["fast"]),"A","formal")
        if result["n"]!=192 or result["language_protocol"]!=bank["sha256"]:
            raise ValueError(f"Incomplete formal result for {row['label']}")
        folder=q.EVALUATION/row["label"]/"formal/A"
        wins=0
        for seed in bank["seeds"]:
            episode=folder/f"seed-{seed}"
            if episode.is_symlink():
                origin=episode.resolve().parent
                sha=bank["review"]["first96_sha256"]
                checkpoint=read(origin/"summary.json")["checkpoint"]
            else:
                sha=bank["sha256"]
                checkpoint=row["fast"]
            wins+=check_episode(episode,seed,bank["by_seed"][str(seed)],sha,checkpoint,row.get("noise_panel",1))
        if wins!=result["success"]:raise ValueError(f"Win count mismatch for {row['label']}")
        results.append(dict(model=row["model"],step=row["step"],roles=row["roles"],noise_panel=row.get("noise_panel",1),success=result["success"],n=192))
        q.save(q.STATE/"eval192-results.json",results)
        q.save(q.STATE/"eval192-grouped-scores.json",grouped_scores(results))


def run_expanded(q):
    priority = (q.STATE/"cabinet-priority/request.json").exists()
    if priority:
        subprocess.run([q.PY,"-uB",str(q.OPS/"cabinet_priority.py")],cwd=q.B,check=True)
    q.status("official_cohort", target=192, directory=str(BANK.parent))
    bank=ensure()
    plan=make_plan(q,bank)
    import size_slot2_jobs as slot2
    slot2.validate(q,bank)
    order=READY_ORDER
    results=[]
    score(q,bank,sorted((r for r in plan["models"] if r["model"] in order),
                        key=lambda r:order.index(r["model"])),results)
    slot2.run(q,bank,results)
    from size_slot3_jobs import run_if_requested
    run_if_requested(q)
    for item in plan["pending_weights"]:
        spec=plan["training"][item["model"]]
        if item["model"]=="prompt-task-256-cspd-muon":
            from size_keep_eval_prompts import start
            start()
        q.train(spec["stage"],spec["length"],steps=spec["steps"],recipe=spec["recipe"])
    if plan["pending_weights"]:plan=make_plan(q,bank)
    if plan["pending_weights"]:raise RuntimeError("A requested final checkpoint is missing")
    score(q,bank,[r for r in plan["models"] if r["model"] not in order],results)
    q.save(q.STATE/"complete.json",dict(complete=True,scenes=192,conditions=["A"],models=results,data_processing="off_queue"))
    q.status("sorting_evaluations_complete",guidance="awaiting_decision",output=str(q.OUT))
    from cabinet_experiment import run as cabinet_run
    if not priority:
        cabinet_run(q)
    subprocess.run([q.PY,"-uB",str(q.OPS/"size_gpu_handoff.py"),"resume"],cwd=q.B,check=True)
