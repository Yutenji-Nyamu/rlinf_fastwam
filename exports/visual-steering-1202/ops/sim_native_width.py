"""Scale a single isolated replay to the historical per-card simulation width."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json, os, shutil, sys, time, traceback
import sim_trial_queue as s


def tapes(box):
    import numpy as np
    from hashlib import sha256
    from sim_trial_twin import SRC,BANK
    from size_policy_service import SizePolicy,batched_pi05
    bank=s.read(BANK)["seeds"]
    service=SizePolicy(Path(s.read(SRC/"seed-0/initial.json")["checkpoint"]),
        Path(s.setting("--pi05-rlinf-repo")),0,8,0,box/"policy.jsonl")
    try:
        for i,seed in enumerate(bank[1:4],1):
            folder=SRC/f"seed-{seed}"
            with np.load(folder/"input-0000.npz",allow_pickle=False) as data:
                obs=dict(main_images=data["model_head"][None],wrist_images=data["wrists"][None],
                         extra_view_images=None,states=data["state"][None],
                         task_descriptions=[s.read(folder/"initial.json")["goal"]])
            noise=[int.from_bytes(sha256(f"sim56:{8*i+j}".encode()).digest()[:8],"big")%(2**63-1) for j in range(8)]
            req=[dict(obs,**{batched_pi05.REQUEST_KEY:dict(seed=seed,call=0,noise_seed=n)}) for n in noise]
            act=np.stack([x["action"] for x in service._predict_group(req)])
            assert act.shape==(8,50,14) and np.isfinite(act).all()
            np.savez(box/str(i)/"group.npz",actions=act,noise=noise)
    finally:
        service.batches.close()


def variant(key,home,prev):
    label={"TE":"pool","TG":"setup"}[key]
    base=s.read(prev/key/label/"summary.json")
    trial=home/key/(label+"_engine")/"summary.json"
    if trial.is_file():
        t=s.read(trial)
        if not any(t["differences"].values()) and t["setup"]<base["setup"] and t["wall"]<base["wall"]:
            return label+"_engine"
    return label


def profile(key,home,prev):
    card=s.CASES[key][0]
    box=home/"width"/key
    box.mkdir(parents=True)
    label=variant(key,home,prev)
    env=s.environment(card)
    env.update(SIM_BENCH_TRACE="1",SIM_TWIN_TASK="put_object_cabinet")
    for rank in range(4):
        (box/str(rank)/label).mkdir(parents=True)
    if key=="TG":
        shutil.copyfile(prev/key/"group.npz",box/"0/group.npz")
        s.bound([s.setting("--pi05-python"),"-uB",Path(__file__),"tapes",box],
            env,s.B/"rpent",box/"policy.log",480,card)
    def worker(i):
        case=box/str(i)/label
        t0=time.time()
        wall=s.bound([s.AP,"-uB",s.OPS/"sim_trial_twin.py",key,case,label],
            dict(env,SIM_REPLAY_SHARD=str(i)),s.B/"rpent",case/"twin.log",1480,card)
        meta=s.read(case/"lane-0.json")
        rows=meta["episodes"]
        mem=s.read(case/"twin.memory.json")
        builds=[json.loads(line) for line in (case/"build.jsonl").read_text().splitlines()]
        assert len(rows)==len(builds)==(12 if key=="TE" else 8)
        assert all(r["physics_ticks"]==r["checks"] for r in rows)
        return dict(shard=i,wall=wall,setup=meta["setup_seconds"],seconds=meta["seconds"],
            finished=time.time()-origin,started=t0-origin,peak_mib=mem["sampled_card_peak_mib"],memory_log=mem,
            run=meta["seconds"]-meta["setup_seconds"],seeds=[r["seed"] for r in rows],
            calls=meta["planner_stats"],actions=sum(r["steps"] for r in rows),
            ticks=sum(r["physics_ticks"] for r in rows),checks=sum(r["checks"] for r in rows),
            first_obs=sum(r["elapsed"]["get_obs"] for r in builds))
    print(time.ctime(),key,label,flush=True)
    origin=time.time()
    with ThreadPoolExecutor(4) as pool:
        rows=list(pool.map(worker,range(4)))
    elapsed=time.time()-origin
    old={"TE":"pool","TG":"setup"}[key]
    diff=s.compare(key,prev/key/old,box/"0"/label)
    elapsed_actions=sum(r["actions"] for r in rows)
    result=dict(active=label,card=card,wall=elapsed,workers=rows,previous_first_shard=diff,
        actions=elapsed_actions,actions_s=elapsed_actions/elapsed,
        simultaneous=sum(len(r["seeds"]) for r in rows),peak_mib=max((r["peak_mib"] for r in rows if r["peak_mib"] is not None),default=None))
    s.save(box/"full.json",result)
    print(key,elapsed_actions,elapsed,diff,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="tapes":
        tapes(Path(sys.argv[2]))
    else:
        sys.path.append(str(Path.home()/"deployment-20261130/dojo-kit-reuse56"))
        home,prev=map(Path,sys.argv[1:3])
        with ThreadPoolExecutor(2) as pool:
            jobs={k:pool.submit(profile,k,home,prev) for k in ("TE","TG")}
            for k,t in jobs.items():
                try:t.result()
                except Exception:(home/(k+".width.error")).write_text(traceback.format_exc())
