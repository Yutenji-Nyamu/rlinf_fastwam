"""Turn a complete evaluation cohort into reusable native successes and teacher attempts."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import os
from pathlib import Path
import subprocess

import numpy as np
from size_dev_recovery import read, recover_one, save, source_data, trace_entry
from size_runtime import AP, B, OUT, EVALUATION, environment, setting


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
    source=Path(item["origins"][0])
    if not item["success"]:
        outcome=recover_one(source,case,item["entry"],card)
        if outcome["status"]!="recovered":
            return dict(status=outcome["status"],case=str(case))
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


def run(root,seeds,branches,output):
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
    cache=output.parent/"cases"
    cache.mkdir(exist_ok=True)
    results={}
    def snapshot():
        pools={key:[] for key in ("raw","marked","recovery")}
        for ident in sorted(results):
            for key,row in results[ident].get("pools",{}).items():
                pools[key].append(row)
        save(output/"pool.json",dict(schema="size-eval-feedback-v1",**pools))
        save(output/"progress.json",dict(total_rollouts=len(seeds)*len(branches),unique=len(items),
             unique_success=sum(i["success"] for i in items),unique_failure=sum(not i["success"] for i in items),
             finished=len(results),pool_counts={k:len(v) for k,v in pools.items()},
             results={ident:results[ident]["status"] for ident in sorted(results)}))
    # Independent processes isolate SAPIEN and CuRobo; dense positive packing is CPU-only.
    with ThreadPoolExecutor(max_workers=2) as packers, ThreadPoolExecutor(max_workers=3) as g5, ThreadPoolExecutor(max_workers=3) as g6:
        jobs={}
        physics=0
        for item in items:
            key=item["scene"]
            path=cache/key/"feedback.json"
            if path.is_file():
                saved=read(path)
                if saved["status"] in ("natural_success","recovered","teacher_unsolved"):
                    results[key]=saved
                    continue
            dense=item["success"] and (Path(item["origins"][0])/"observations.zip").exists()
            card=5+physics%2
            executor=packers if dense else (g5 if card==5 else g6)
            if not dense:
                physics+=1
            jobs[executor.submit(process,item,cache,card)]=key
        snapshot()
        for future in as_completed(jobs):
            key=jobs[future]
            try:
                answer=future.result()
            except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as exc:
                answer=dict(status="deferred_data_or_execution_error",error_type=type(exc).__name__,case=str(cache/key))
            results[key]=answer
            save(cache/key/"feedback.json",answer)
            snapshot()
    pending={k:v["status"] for k,v in results.items() if v["status"] not in ("natural_success","recovered","teacher_unsolved")}
    save(output/"round-complete.json",dict(evaluated=len(seeds)*len(branches),unique=len(items),handled=len(results),
          pending=pending,pool=str(output/"pool.json")))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("label")
    cli.add_argument("seeds",type=Path)
    cli.add_argument("branches",nargs="+",choices=("A","B"))
    args=cli.parse_args()
    run(EVALUATION/args.label/"formal",read(args.seeds)["seeds"],args.branches,OUT/"feedback"/args.label)
