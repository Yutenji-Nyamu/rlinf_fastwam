"""Replay the same production-width fixed action wave, including process teardown each time."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json, os, shutil, sys, time, traceback
sys.path.append(str(Path(__file__).resolve().parents[4]/"ops"))
sys.path.append(str(Path.home()/"deployment-20261130/dojo-kit-reuse56"))
import sim_trial_queue as s

def wave(root,key,tag):
    prior=root.parent/"accel59"/"width"/key
    card=s.CASES[key][0]
    twin=key.startswith("T")
    change={"TE":"pool","TG":"setup"}.get(key,tag)
    num=2 if key=="DE" else 4
    here=root/key/tag
    here.mkdir(parents=True)
    for i in range(num):
        p=here/str(i)
        (p/"case").mkdir(parents=True)
        if key!="TE":
            tape="group.npz" if twin else "tape.npz"
            shutil.copyfile(prior/str(i)/tape,p/tape)
        if not twin:
            # All trials on this shard use the same local Kit caches.
            cache=root/key/f"cache-{i}"
            cache.mkdir(exist_ok=True)
            (p/"cache").symlink_to(cache)
    env=s.environment(card) if twin else {}
    def worker(i):
        case=here/str(i)/"case"
        started=time.monotonic()-origin
        if twin:
            worker_env=dict(env,SIM_BENCH_TRACE="1",SIM_REPLAY_SHARD=str(i),SIM_TWIN_TASK="put_object_cabinet")
            worker_env["PYTHONPATH"]+=os.pathsep+str(s.B/"ops")
            s.bound([s.AP,"-uB",s.OPS/"sim_trial_twin.py",key,case,change],worker_env,s.B/"rpent",case/"twin.log",1500,card)
            raw=s.read(case/"lane-0.json")
            rows=raw["episodes"]
            nested=[json.loads(l)for l in (case/"build.jsonl").read_text().splitlines()]
            rec=dict(setup=raw["setup_seconds"],step=raw["seconds"]-raw["setup_seconds"],
                first=sum(l["elapsed"]["get_obs"] for l in nested),
                ticks=sum(r["physics_ticks"] for r in rows),actions=sum(r["steps"] for r in rows),
                score_checks=sum(r["checks"] for r in rows),lanes=len(rows),calls=raw["planner_stats"])
        else:
            s.dojo(case,key,change,card,shard=i)
            raw=s.read(case/"worker/measurement.json")
            rec=dict(setup=raw["reset_s"],step=raw["step_s"],lanes=len(raw["ids"]),
                     actions=raw["steps"]*len(raw["ids"]),metrics=raw["reset_nested"],
                     settings={k:raw.get(k)for k in ["threads","dispatcher","pacing","unpaced","renderer","skipped","manual"]})
        end=time.monotonic()-origin
        mem=s.read(case/("twin.memory.json" if twin else "native.memory.json"))
        rec.update(i=i,start=started,end=end,total=end-started,other=end-started-rec["setup"]-rec["step"],mem=mem)
        return rec
    print(time.ctime(),key,tag,"start",flush=True)
    origin=time.monotonic()
    with ThreadPoolExecutor(num) as pool:
        rows=list(pool.map(worker,range(num)))
    wall=time.monotonic()-origin
    out=dict(tag=tag,route=key,elapsed=wall,workers=rows,lanes=sum(i["lanes"] for i in rows),
             critical=max(rows,key=lambda i:i["end"])["i"])
    s.save(here/"wave.json",out)
    print(time.ctime(),key,tag,round(wall,2),flush=True)
    for i,row in enumerate(rows):
        src=prior/str(i)/(change if twin else "ref") if tag=="ref" else root/key/"ref"/str(i)/"case"
        row["compare"]=s.compare(key,src,here/str(i)/"case")
        if not twin and tag not in ("ref","repeat"):
            row["vs_repeat"]=s.compare(key,root/key/"repeat"/str(i)/"case",here/str(i)/"case")
    s.save(here/"wave.json",out)

def run(key,root,tag):
    try:wave(root,key,tag)
    except Exception:
        (root/f"{key}-{tag}.error").write_text(traceback.format_exc())
        traceback.print_exc()

if __name__=="__main__":
    root=Path(sys.argv[1])
    conf=s.read(root.parent.parent/"queue.json")
    assert conf["stage"]=="simulator_replay" and Path(conf["directory"])==root
    for tasks in [("TE","TG"),("DE","DG")]:
        for tag in ("ref","repeat"):
            with ThreadPoolExecutor(2)as pool:
                list(pool.map(lambda k:run(k,root,tag),tasks))
    extra=root/"src/sim_more.py"
    if extra.exists():
        from sim_more import experiments
        experiments(root,run)
