"""Use existing GPU namespaces and the existing Dojo queue handoff."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
import traceback

def read(path):
    return json.loads(path.read_bytes())
def save(path,row):
    tmp=path.with_suffix(".new")
    tmp.write_text(json.dumps(row))
    tmp.replace(path)

def run_one(spec,root,formal,plan,variant):
    gpu,official,native_env=spec
    case=root/f"g{gpu}-{variant}"
    box=case/"worker"
    box.mkdir(parents=True,exist_ok=True)
    save(case/"active-renderer.json",{"training":"chunk"})
    cfg=read(formal/f"native-g{gpu}.json")
    assert cfg["gpu"]==gpu and cfg["device_view"]["uuid"]
    start=time.time()
    save(box/"case.json",dict(variant=variant,gpu=gpu,lanes=list(range(32)),start=start,baseline=str(root/f"g{gpu}-base"/"worker")))
    pos=next(i for i,a in enumerate(official) if a.endswith("/device_entry.py"))
    argv=list(official[pos-2:])
    assert argv[0]==plan["native_python"] and argv[3].endswith(f"native-g{gpu}.json")
    argv[3]=str(box/"config.json")
    entry=next(i for i,a in enumerate(argv) if a.endswith("/native_entry.py"))
    argv[entry]=str(root/"trial_entry.py")
    argv[argv.index("--num_envs")+1]="32"
    argv[argv.index("--port")+1]=str(61300+gpu)
    if variant=="tree-off":
        argv[argv.index("--kit_args")+1]+=" --/app/extensions/excluded/0=omni.kit.window.stage"
    with tempfile.TemporaryDirectory(prefix=f"dojo-ab-{gpu}-") as tmp:
        sock=Path(tmp)/"rpc"
        cfg.update(output=str(box),socket=str(sock),num_envs=32,train_sim_processes=4,eval_sim_processes=4,
                   eval_envs_per_card=32,eval_renderer="chunk",bottle_geometry=False,fresh_process_per_wave=False)
        save(box/"config.json",cfg)
        save(box/"next-mode.json","eval")
        src=Path(plan["training_source"])
        extra=[str(root),str(src/"tools/dojo_grpo"),str(src/"rlinf/envs/robodojo"),native_env.get("PYTHONPATH","")]
        env=dict(native_env,DOJO_GRPO_NATIVE_CONFIG=str(box/"config.json"),DOJO_AB_VARIANT=variant,
                 ROBODOJO_RUN_ID=f"ab-{gpu}-{variant}",PYTHONPATH=":".join(extra))
        modelenv={**os.environ,**read(formal/"training-environment.json")}
        modelenv.update(CUDA_VISIBLE_DEVICES=cfg["device_view"]["uuid"],PYTHONPATH=str(src)+":"+modelenv.get("PYTHONPATH",""),OMP_NUM_THREADS="2")
        modelcmd=[plan["python"],"-uB",str(root/"policy_ab.py"),str(formal),str(box),str(sock),cfg["authkey"]]
        children=[]
        try:
            for nm,cmd,cwd,vars_ in (("sim",argv,plan["native_repo"],env),("policy",modelcmd,str(src),modelenv)):
                with (case/(nm+".log")).open("w") as log:
                    children.append(subprocess.Popen(cmd,cwd=cwd,env=vars_,stdin=subprocess.DEVNULL,
                        stdout=log,stderr=subprocess.STDOUT,start_new_session=True))
            until=time.monotonic()+22*60
            while children[1].poll() is None and time.monotonic()<until:
                if children[0].poll() not in (None,0) and not (box/"closing").exists():
                    raise RuntimeError(f"{case.name} simulator exited {children[0].returncode}")
                time.sleep(.75)
            if children[1].poll()!=0 or not (box/"result.json").is_file():
                raise RuntimeError(f"{case.name} policy exited {children[1].poll()}")
        finally:
            for child in children:
                if child.poll() is None:
                    try:os.killpg(child.pid,signal.SIGTERM)
                    except ProcessLookupError:pass
            for child in children:
                try: child.wait(10)
                except subprocess.TimeoutExpired:
                    try:os.killpg(child.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
                    child.wait()

def run_job(root,full,plan):
    assert sorted(x[0] for x in full)==[5,6]
    formal=Path(plan["training_source"]).parent
    save(root/"started.json",dict(time=time.time(),step=read(root/"ready.json")["step"]))
    def run_card(spec):
        gpu=spec[0]
        opts=["planner-off","tree-off"] if gpu==5 else ["tree-off","planner-off"]
        for mode in ["base",*opts,"repeat"]:
            try:
                if not (root/f"g{gpu}-{mode}"/"worker"/"result.json").exists():
                    run_one(spec,root,formal,plan,mode)
            except Exception:
                (root/f"error-g{gpu}-{mode}.txt").write_text(traceback.format_exc())
                if mode=="base":break
    try:
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(run_card,full))
    finally:
        save(root/"released.json",dict(time=time.time()))

