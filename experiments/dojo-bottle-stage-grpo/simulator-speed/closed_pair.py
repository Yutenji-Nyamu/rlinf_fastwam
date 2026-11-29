"""Run two independent, paired policy evaluations in isolated simulator generations."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from trial import put,sample_memory
ROOT=Path(__file__).resolve().parent

def environment(loop):
    from bottle_geometry import reuse_bottom
    from utils.transformer import calc_polygon
    loop.pools["train"]=loop.pools["eval"]
    loop.invalid_layouts["train"]=set()
    reset=loop.reset
    def wrapped(request):
        result=reset(request)
        parser=loop.env.reward_manager.func_parser
        parser.is_A_on_B_bottom=lambda args:reuse_bottom(parser,args,calc_polygon)
        return result
    loop.reset=wrapped
    loop.serve()

def before(cfg,script):
    gpu=cfg["gpu"]
    root=ROOT/"closed"
    base=root/f"gpu{gpu}"
    if not (root/"armed").is_file() or os.environ.get("DOJO_RESET_PAIR_CHILD"):
        return
    assert gpu in (5,6) and os.environ.get("DOJO_PRIVATE_GPU_VIEW")==cfg["device_view"]["uuid"]
    try:base.mkdir()
    except FileExistsError:return
    deploy=Path(cfg["output"]).parent
    plan=json.loads((deploy/"plan.json").read_text())
    count=2 if gpu==5 else 1
    limit=32//count
    (base/"active-renderer.json").write_bytes((deploy/"active-renderer.json").read_bytes())
    put(base/"spec.json",{"processes":count,"gpu":gpu,"key":cfg["authkey"],"time":time.time()})
    processes=[]
    peak=None
    begin=time.monotonic()
    try:
        for i in range(count):
            box=base/f"part{i}";box.mkdir()
            shadow={**cfg,"num_envs":limit,"output":str(box),"socket":str(box/"env.sock"),"bottle_geometry":False,"fresh_process_per_wave":False}
            put(box/"cfg.json",shadow)
            argv=list(sys.argv[1:])
            argv[argv.index("--num_envs")+1]=str(limit)
            argv[argv.index("--port")+1]=str(61400+gpu*10+i)
            pos=argv.index("--kit_args")+1
            argv[pos]=" ".join([f"--/app/userConfigPath={box}/user.config.json" if x.startswith("--/app/userConfigPath=") else x for x in argv[pos].split()]+[f"--/log/file={box}/kit.log"])
            env={**os.environ,"DOJO_GRPO_NATIVE_CONFIG":str(box/"cfg.json"),"DOJO_RESET_PAIR_CHILD":str(box),"DOJO_POLICY_PAIR_CHILD":"1","DOJO_PERF_REPLAY_CHILD":str(box),"ROBODOJO_RUN_ID":f"bottle_policy_g{gpu}_p{i}"}
            with (box/"simulator.log").open("w") as log:
                processes.append(subprocess.Popen([sys.executable,"-uB",str(script),*argv],env=env,stdout=log,stderr=subprocess.STDOUT))
        envconf=deploy/"training-environment.json"
        if not envconf.is_file():
            envconf=Path(cfg["socket"]).parent.parent/"training-environment.json"
        env={**os.environ,**json.loads(envconf.read_text()),"CUDA_VISIBLE_DEVICES":cfg["device_view"]["uuid"],"OMP_NUM_THREADS":"2"}
        env['PYTHONPATH']=plan['training_source']+':'+env.get('PYTHONPATH','')
        with (base/"policy.log").open("w") as log:
            model=subprocess.Popen([plan['python'],"-uB",str(ROOT/"closed_policy.py"),str(base),str(deploy)],env=env,cwd=plan['training_source'],stdout=log,stderr=subprocess.STDOUT)
        processes.append(model)
        while model.poll() is None and time.monotonic()-begin<2050:
            if any(p.poll() is not None for p in processes[:-1]) and not (base/"result.json").is_file():
                # A normal child can exit while the policy writer is closing the other shard.
                if not (base/"queries.json").exists() or json.loads((base/"queries.json").read_text())[-1]["done"]!=32:break
            time.sleep(3)
    finally:
        for proc in processes:
            if proc.poll() is None: proc.terminate()
        for proc in processes:
            try:proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill();proc.wait()
        put(base/"released.json",{"time":time.time(),"wall_s":time.monotonic()-begin,"result":(base/"result.json").exists(),"exits":[p.returncode for p in processes]})
