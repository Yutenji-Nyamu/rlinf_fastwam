"""Turn a complete evaluation cohort into reusable native successes and teacher attempts."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from size_dev_recovery import read, recover_one, save, source_data, trace_entry
from size_recovery_moves import held_release_entry, terminal_tests
from size_runtime import AP, B, OUT, EVALUATION, TEACHER_VERSION, environment, setting


def index_round(root, seeds, conditions):
    if not seeds or len(set(seeds))!=len(seeds):
        raise ValueError("Expected distinct seeds from the chosen evaluation cohort")
    items={}
    for branch in conditions:
        for seed in seeds:
            source=root/branch/f"seed-{seed}"
            r=read(source/"result.json")
            if r["condition"]!=branch or r["seed"]!=seed:
                raise ValueError(f"Mismatched evaluation outcome: {source}")
            success=r["native_success"]
            initial,rows,actions=source_data(source,expected_success=success)
            # Identical initial seed, full executed QPOS sequence and native block path
            # make the same physical demonstration across A/B one training example.
            digest=hashlib.sha256(actions.tobytes())
            digest.update(rows[:,1:10].astype("<f4").tobytes())
            ident=f"size-{seed}-{digest.hexdigest()[:24]}"
            if ident in items:
                if items[ident]["success"]!=success:
                    raise ValueError("Identical executed trajectory has conflicting outcomes")
                items[ident]["origins"].append(str(source))
                continue
            entry=None
            if not success:
                entry=trace_entry(rows,initial)
                if entry is None:
                    entry=dict(prefix=max(0,len(rows)-50),observed_step=len(rows),reason="final_unsorted")
            items[ident]=dict(scene=ident,seed=seed,success=success,entry=entry,origins=[str(source)])
    return list(items.values())


def process(item,folder,card):
    ident=item["scene"]
    case=folder/ident
    case.mkdir(parents=True,exist_ok=True)
    origins = [Path(p) for p in item["origins"]]
    source = next((p for p in origins if (p/"observations.zip").is_file()), origins[0]) if item["success"] else origins[0]
    if not item["success"]:
        entry=held_release_entry(source,item["entry"])
        outcome=recover_one(source,case,entry,card)
        if outcome["status"]!="recovered":
            return dict(status=outcome["status"],case=str(case),teacher_version=outcome.get("teacher_version"))
        p=Path(outcome.get("retry_attempt",outcome["attempt"]))
        entry=read(p/"admitted.json")
        return dict(status="recovered",pools={"recovery":dict(entry,scene=ident,seed=item["seed"])})
    script=str(B/"ops/size_success_views.py")
    if not (source/"observations.zip").exists() and not (case/"observations.zip").exists():
        with (case/"replay.log").open("a") as log:
            subprocess.run([AP,"-uB",script,"replay",str(source),str(case),ident],check=True,cwd=B/"rpent",
                           env=environment(card),stdout=log,stderr=subprocess.STDOUT,timeout=2400)
    with (case/"pack.log").open("a") as log:
        subprocess.run([setting("--pi05-python"),"-uB",script,"pack",str(source),str(case),ident],
                       cwd=B,check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1",
                       OPENBLAS_NUM_THREADS="1"),stdout=log,stderr=subprocess.STDOUT,timeout=2400)
    views=read(case/"accepted-views.json")
    return dict(status="natural_success" if "marked" in views else "marked_review_pending",pools=views)


def prepare_round(root,seeds,branches,output):
    output.mkdir(parents=True,exist_ok=True)
    catalogue=output/"inputs.json"
    if catalogue.exists():
        index=read(catalogue)
        if index["seeds"]!=seeds or index["conditions"]!=branches or index["root"]!=str(root):
            raise ValueError("Changed feedback round identity")
        items=index["items"]
    else:
        items=index_round(root,seeds,branches)
        save(catalogue,dict(root=str(root),conditions=branches,seeds=seeds,items=items))
    return items


def snapshot(output, items, results, total_rollouts):
    pools={key:[] for key in ("raw","marked","recovery")}
    for ident in sorted(results):
        for key,row in results[ident].get("pools",{}).items():
            pools[key].append(row)
    save(output/"pool.json",dict(schema="size-eval-feedback-v1",**pools))
    save(output/"progress.json",dict(total_rollouts=total_rollouts,unique=len(items),
         unique_success=sum(i["success"] for i in items),unique_failure=sum(not i["success"] for i in items),
         finished=len(results),pool_counts={k:len(v) for k,v in pools.items()},
         results={ident:results[ident]["status"] for ident in sorted(results)}))


def completed_results(cache,items):
    return {item["scene"]:read(cache/item["scene"]/"feedback.json") for item in items
            if (cache/item["scene"]/"feedback.json").is_file()}


def seal(output,items,cache,total):
    results=completed_results(cache,items)
    if len(results)!=len(items):
        raise ValueError("Cannot seal a round that has unprocessed trajectories")
    snapshot(output,items,results,total)
    pending={k:v["status"] for k,v in results.items() if v["status"] not in ("natural_success","recovered","teacher_unsolved")}
    save(output/"round-complete.json",dict(evaluated=total,unique=len(items),handled=len(results),teacher_version=TEACHER_VERSION,
          pending=pending,pool=str(output/"pool.json")))


def recovery_priority(item):
    issues = terminal_tests(Path(item["origins"][0]))
    return (issues != ["grip"], len(issues), item["seed"])


def run(root,seeds,branches,output,phase="all"):
    items=prepare_round(root,seeds,branches,output)
    cache=output.parent/"cases"
    cache.mkdir(exist_ok=True)
    results=completed_results(cache,items)
    total=len(seeds)*len(branches)
    # Independent processes isolate SAPIEN and CuRobo; dense positive packing is CPU-only.
    with ThreadPoolExecutor(max_workers=2) as packers, ThreadPoolExecutor(max_workers=3) as g5, ThreadPoolExecutor(max_workers=3) as g6:
        jobs={}
        physics=0
        def priority(item):
            if item["success"]:
                dense = any((Path(p)/"observations.zip").is_file() for p in item["origins"])
                return (0 if dense else 1, False, 0, item["seed"])
            return (2, *recovery_priority(item))
        eligible = [item for item in items if phase == "all" or item["success"] == (phase == "success")]
        for item in sorted(eligible, key=priority):
            key=item["scene"]
            path=cache/key/"feedback.json"
            if path.is_file():
                saved=read(path)
                if saved["status"] in ("natural_success","marked_review_pending","recovered") or (
                        saved["status"]=="teacher_unsolved" and saved.get("teacher_version")==TEACHER_VERSION):
                    results[key]=saved
                    continue
            dense=item["success"] and (any((Path(p)/"observations.zip").is_file() for p in item["origins"])
                                       or (cache/key/"observations.zip").is_file())
            card=5+physics%2
            executor=packers if dense else (g5 if card==5 else g6)
            if not dense:
                physics+=1
            jobs[executor.submit(process,item,cache,card)]=key
        snapshot(output,items,results,total)
        for future in as_completed(jobs):
            key=jobs[future]
            try:
                answer=future.result()
            except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as exc:
                answer=dict(status="deferred_data_or_execution_error",error_type=type(exc).__name__,case=str(cache/key))
            results[key]=answer
            save(cache/key/"feedback.json",answer)
            snapshot(output,items,results,total)
    if phase != "success":
        seal(output,items,cache,total)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("label")
    cli.add_argument("seeds",type=Path)
    cli.add_argument("branches",nargs="+",choices=("A","B"))
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument("--success-only",action="store_true")
    mode.add_argument("--recover-remaining",action="store_true")
    mode.add_argument("--index-only",action="store_true",help="Prepare actual outcomes and intervention states on CPU")
    mode.add_argument("--seal",action="store_true",help="Refresh the final manifest from durable per-case outcomes")
    mode.add_argument("--retry-scene",help="Retry a reviewed infrastructure failure once its previous worker has finished")
    cli.add_argument("--gpu",type=int,choices=(5,6),default=5)
    args=cli.parse_args()
    params=(EVALUATION/args.label/"formal",read(args.seeds)["seeds"],args.branches,OUT/"feedback"/args.label)
    if args.index_only:
        items=prepare_round(*params)
        print(dict(rollouts=sum(len(item["origins"]) for item in items), unique=len(items),
                   native_success=sum(item["success"] for item in items),
                   teacher_entries=sum(item["entry"] is not None for item in items)),flush=True)
    elif args.seal:
        items=prepare_round(*params)
        seal(params[-1],items,params[-1].parent/"cases",len(params[1])*len(params[2]))
    elif args.retry_scene:
        import fcntl
        items=prepare_round(*params)
        item=next(i for i in items if i["scene"]==args.retry_scene and not i["success"])
        cache=params[-1].parent/"cases"
        case=cache/item["scene"]
        with (case/"retry.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            previous=read(case/"feedback.json")
            if previous["status"] in ("infrastructure_error","diagnosis_deferred","pack_error","deferred_data_or_execution_error"):
                answer=process(item,cache,args.gpu)
                save(case/"feedback.json",answer)
                print(json.dumps({"scene":item["scene"],"status":answer["status"]}),flush=True)
    else:
        run(*params,phase="success" if args.success_only else "recovery" if args.recover_remaining else "all")
        if args.recover_remaining:
            folder = params[-1]
            completion = read(folder/"round-complete.json")
            transient = {"infrastructure_error","diagnosis_deferred","pack_error","deferred_data_or_execution_error"}
            retry = [scene for scene,value in completion["pending"].items() if value in transient]
            receipt = folder/"transient-retry.json"
            if retry and (not receipt.exists() or read(receipt).get("teacher_version") != TEACHER_VERSION):
                run(*params, phase="all")
                save(receipt,dict(teacher_version=TEACHER_VERSION,retried=retry,
                                  remaining=read(folder/"round-complete.json")["pending"]))
