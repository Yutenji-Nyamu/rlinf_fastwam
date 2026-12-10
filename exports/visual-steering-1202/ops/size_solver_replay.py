"""Compare fresh native processes on identical policy actions and start scenes."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from size_runtime import B, AP, OUT, EVALUATION, environment
from size_official_cohort import read, save

ROOT=OUT/"checks/solver-availability-v1"
OLD=EVALUATION/"base-official96-training-seen-v2/formal/A"
BANK=B/"public/size-official96-training-seen-v2.json"
RECEIPT=B/"size-ranking-1207/solver-cache-verified.json"


def worker(seed, mode):
    import numpy as np
    from size_eval_episode import Episode, Pi05VLAClient, points
    from size_solver_cache import enable, identity
    import toppra.solverwrapper as solvers
    src=OLD/f"seed-{seed}"
    target=ROOT/mode
    target.mkdir(exist_ok=True,parents=True)
    signature=identity()
    solvers_seen=enable() if mode in ("cached","reset-original","reset-frozen") else solvers.available_solvers(False)
    Pi05VLAClient.validate_contract=lambda self: None
    args=SimpleNamespace(output=target, condition="A", instruction_manifest=BANK,
                         policy_endpoint="http://127.0.0.1:1",checkpoint=read(src/"initial.json")["checkpoint"])
    args.screened_reset=mode=="reset-frozen"
    tick=time.monotonic()
    episode=Episode(args,seed)
    init_seconds=time.monotonic()-tick
    state=hashlib.sha256();rgb=hashlib.sha256();actions_hash=hashlib.sha256()
    start=time.monotonic();cpu=0.;steps=0;frames=0
    for path in sorted(src.glob("input-*.npz")):
        obs,_=episode.observe()
        for key in ("head","left_wrist","right_wrist"):rgb.update(obs["views"][key]["rgb"].tobytes())
        frames+=1
        with np.load(path,allow_pickle=False) as batch: actions=batch["actions"]
        for a in actions:
            tick=time.monotonic()
            episode.task.take_action(a.astype(np.float64),action_type="qpos")
            cpu+=time.monotonic()-tick
            steps+=1;actions_hash.update(a.tobytes())
            robot=episode.env._robot_state(episode.sub)
            for v in (robot["qpos_target14"],robot["left_tcp_pose"],robot["right_tcp_pose"],points(episode.task)):
                state.update(np.asarray(v).tobytes())
            state.update(bytes([bool(episode.task.eval_success)]))
            if episode.task.eval_success or steps>=episode.limit:break
        if episode.task.eval_success or steps>=episode.limit:break
    obs,_=episode.observe()
    for key in ("head","left_wrist","right_wrist"):rgb.update(obs["views"][key]["rgb"].tobytes())
    row=dict(seed=seed,mode=mode,steps=steps,camera_observations=frames+1,success=bool(episode.task.eval_success),
             state=state.hexdigest(),rgb=rgb.hexdigest(),actions=actions_hash.hexdigest(),solver=solvers_seen,
             probe_sha256=signature,seconds=time.monotonic()-start,take_action_seconds=cpu,setup_seconds=init_seconds)
    episode.env.offload(clear_cache=True)
    save(target/f"result-{seed}.json",row)


def run(reset=False):
    ROOT.mkdir(parents=True,exist_ok=True)
    records=[read(f) for f in OLD.glob("seed-*/result.json")]
    chosen=[min((r for r in records if r["native_success"]==success),key=lambda r:(r["steps"],r["seed"])) for success in (True,False)]
    modes=("reset-original","reset-frozen") if reset else ("original","cached")
    def paired(index):
        seed=chosen[index]["seed"]
        for mode in (modes if index==0 else reversed(modes)):
            with (ROOT/f"{seed}-{mode}.log").open("ab") as f:
                subprocess.run([AP,"-Bu",__file__,str(seed),mode],cwd=B/"rpent",env=environment(5+index),
                               stdout=f,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(2) as pool:list(pool.map(paired,(0,1)))
    rows=[];match=True
    for source in chosen:
        a,b=[read(ROOT/m/f"result-{source['seed']}.json") for m in modes]
        different=[k for k in ("steps","camera_observations","success","state","rgb","actions","solver","probe_sha256") if a[k]!=b[k]]
        match &= not different and (a["steps"],a["success"])==(source["steps"],source["native_success"])
        rows.append(dict(seed=a["seed"],original=a,cached=b,different=different))
    report=dict(equivalent=bool(match),probe_sha256=rows[0]["original"]["probe_sha256"],cases=rows)
    save(ROOT/("reset-comparison.json" if reset else "comparison.json"),report)
    timing="setup_seconds" if reset else "take_action_seconds"
    if match and sum(r["cached"][timing] for r in rows)<sum(r["original"][timing] for r in rows):
        save(RECEIPT.with_name("screened-reset-verified.json") if reset else RECEIPT,report)


if __name__=="__main__":
    if len(sys.argv)==1:run()
    elif sys.argv[1:]==["reset"]:run(True)
    else:worker(int(sys.argv[1]),sys.argv[2])
