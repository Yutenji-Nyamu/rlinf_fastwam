"""One replay wave, official per-card Dojo width, last formal policy and fixed noise."""
from concurrent.futures import ThreadPoolExecutor
import json, sys, time, traceback
from pathlib import Path
import sim_trial_queue as s


def run(key,root):
    card=s.CASES[key][0]
    n=2 if key=="DE" else 4
    folder=root/"width"/key
    folder.mkdir(parents=True)
    for i in range(n):
        (folder/str(i)).mkdir()
    s.dojo_policy(card,folder,"width")
    def step(i):
        case=folder/str(i)/tag
        case.mkdir()
        t0=time.monotonic()
        elapsed=s.dojo(case,key,tag,card,shard=i)
        t1=time.monotonic()
        rec=s.read(case/"worker/measurement.json")
        rec.pop("prompts")
        prior=folder/str(i)/"ref"
        if tag!="ref":
            rec["comparison"]=s.compare(key,prior,case)
        log=s.read(case/"native.memory.json")
        mem=log["sampled_card_peak_mib"]
        return dict(process=i,start=t0-origin,end=t1-origin,wall=elapsed,peak_mib=mem,memory_log=log,**rec)
    for tag in ("ref","threads4","skip_reads","repeat"):
        if tag=="threads4" and not all(r.get("dispatcher") is True and r.get("threads")!=4 for r in ref):
            continue
        if tag=="skip_reads" and (folder/"threads4.json").exists():continue
        if key=="DE" and tag!="ref":
            continue
        print(time.ctime(),key,tag,"start",flush=True)
        origin=time.monotonic()
        with ThreadPoolExecutor(n) as pool:
            tasks=[pool.submit(step,i)for i in range(n)]
        wall=time.monotonic()-origin
        if any(t.exception() for t in tasks):
            (folder/(tag+".error")).write_text("\n".join(str(t.exception()) for t in tasks))
            if tag=="ref":
                raise RuntimeError(f"{key} {tag} see worker logs")
            continue
        rows=[t.result()for t in tasks]
        if tag=="ref":ref=rows
        if tag=="repeat":
            for i,r in enumerate(rows):
                tested=folder/str(i)/("threads4" if (folder/"threads4.json").exists() else "skip_reads")
                if (tested/"worker/measurement.json").exists():
                    r["candidate_vs_warm"]=s.compare(key,folder/str(i)/tag,tested)
        result=dict(wall=wall,route=key,card=card,variant=tag,workers=rows,
                    sampled_peak_mib=max((r["peak_mib"] for r in rows if r["peak_mib"] is not None),default=None),
                    environments=sum(len(r["ids"])for r in rows),
                    actions=sum(r["steps"]*len(r["ids"])for r in rows))
        s.save(folder/(tag+".json"),result)
        print(key,tag,round(wall,2),result["environments"],result["actions"],flush=True)


if __name__=="__main__":
    sys.path.append(str(Path.home()/"deployment-20261130/dojo-kit-reuse56"))
    root=Path(sys.argv[1])
    if (root/"round59/DE/spatial/worker/spatial-lod.npz").exists():
        try:
            import sim_deghost
            print(time.ctime(),"testing head residuals",flush=True)
            sim_deghost.run(root)
        except Exception:(root/"ghost.error").write_text(traceback.format_exc())
    with ThreadPoolExecutor(2) as pool:
        jobs={key:pool.submit(run,key,root) for key in ("DE","DG")}
        for k,task in jobs.items():
            try:task.result()
            except Exception:(root/(k+".width.error")).write_text(traceback.format_exc())
