"""Reusable cabinet benchmarks. Keep the solver and success test of each route."""
import sys, os, time, shutil, json, subprocess, traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sim_trial_queue as suite

def run_route(key,folder,labels):
    sys.path.append(str(Path.home()/"deployment-20261130/dojo-kit-reuse56"))
    card = suite.CASES[key][0]
    box=folder/key
    box.mkdir(exist_ok=True)
    env=suite.environment(card)
    env.update(SIM_TWIN_TASK="put_object_cabinet",SIM_BENCH_TRACE="1")
    if key=="TG" and not (box/"group.npz").exists():
        suite.bound([suite.setting("--pi05-python"),"-uB",suite.OPS/"sim_trial_twin.py","tape",box],
                    env,suite.B/"rpent",box/"policy.log",360,card)
    ref=box/"ref"
    for label in labels:
        case=box/label
        case.mkdir()
        print(time.ctime(),key,label,"started",flush=True)
        try:
            wall=suite.bound([suite.AP,"-uB",suite.OPS/"sim_trial_twin.py",key,case,label],
                    env,suite.B/"rpent",case/"twin.log",720,card)
            data=suite.read(case/"lane-0.json")
            diff=suite.compare(key,ref,case) if label!="ref" else {}
            suite.save(case/"summary.json",dict(mode=label,wall=wall,setup=data["setup_seconds"],
                    action=data["seconds"]-data["setup_seconds"],differences=diff,
                    planner=data["planner_stats"],peak=suite.read(case/"twin.memory.json")))
            print(key,label,wall,data["setup_seconds"],data["seconds"]-data["setup_seconds"],diff,flush=True)
        except Exception:
            (case/"error.txt").write_text(traceback.format_exc())
            print(time.ctime(),key,label,"error",flush=True)
            if label=="ref": raise

def side(key,folder):
    run_route(key,folder,["ref","paired"]+(["pool"] if key=="TE" else []))
    # Extra comparisons are submitted explicitly as JSON while the slot is reserved.
    for n in range(1,10):
        request=folder/(key+"-next"+str(n)+".json")
        if not request.is_file():break
        mode=suite.read(request)["mode"]
        if mode=="setup":run_route(key,folder,["setup"])
        elif mode=="spatial" and key=="TG":
            with (folder/"spatial.log").open("ab") as stream:
                subprocess.run([sys.executable,"-Bu",suite.OPS/"sim_spatial_refine.py",folder],
                               stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=1100)
        else:raise ValueError(mode)
    print(key,"finished",time.ctime(),flush=True)

if __name__=="__main__":
    folder=Path(sys.argv[1])
    with ThreadPoolExecutor(2) as pool:
        results={k:pool.submit(side,k,folder) for k in ("TE","TG")}
        for key,f in results.items():
            try:f.result()
            except Exception:(folder/(key+"-error.txt")).write_text(traceback.format_exc())
