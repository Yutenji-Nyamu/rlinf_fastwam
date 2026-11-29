"""Two live simulator configurations share one frozen policy on the control GPU."""
from pathlib import Path
import json, os, subprocess, sys, time
from scaling_trial import ROOT, child, finish, save

def start(cfg, script):
    gpu=cfg["gpu"]
    run=ROOT/f"gpu{gpu}"
    if gpu==5:
        from eight_capacity import probe
        probe(cfg,script)
        from intermediate import measure_if_feasible
        measure_if_feasible(cfg,script)
    sizes={}
    for path in run.glob("workers*/case.json"):
        case=json.loads(path.read_text())
        count=int(path.parent.name[7:])
        if case["reports"]==count:
            results=[json.loads(p.read_text()) for p in sorted(path.parent.glob("part*/result.json"))]
            sizes[count]=max(r["end"] for r in results)-case["start"]
    if not sizes:
        return
    # GPU 6 repeats the verified 2x16 control. GPU 5 tests the fastest larger size that actually finished.
    large=[x for x in sizes if x>2]
    n=(2 if 2 in sizes else min(sizes)) if gpu==6 else (min(large,key=sizes.get) if large else min(sizes,key=sizes.get))
    from intermediate import widths_for
    widths=widths_for(n)
    base=ROOT/"policy"/f"gpu{gpu}"
    base.mkdir(parents=True,exist_ok=True)
    deploy=Path(cfg["output"]).parent
    (base/"active-renderer.json").write_bytes((deploy/"active-renderer.json").read_bytes())
    save(base/"spec.json",dict(processes=n,widths=widths,gpu=gpu,key=cfg["authkey"],start=time.time()))
    procs=[]
    try:
        for i in range(n):
            box=base/f"part{i}";box.mkdir()
            procs.append(child(dict(cfg,bottle_geometry=False),script,box,widths[i],i,box/"env.sock",dict(DOJO_SCALING_CHILD="1", DOJO_SCALING_POLICY="1",ROBODOJO_RUN_ID=f"scale_policy_g{gpu}_{i}"),60400))
        if gpu==6:
            plan=json.loads((deploy/"plan.json").read_text())
            env={**os.environ,**json.loads((deploy/"training-environment.json").read_text()),"CUDA_VISIBLE_DEVICES":cfg["device_view"]["uuid"],"OMP_NUM_THREADS":"2"}
            env["PYTHONPATH"]=plan["training_source"]+":"+env.get("PYTHONPATH","")
            with (base/"policy.log").open("w") as log:
                procs.append(subprocess.Popen([plan["python"],"-uB",str(Path(__file__).with_name("dual_policy.py")),str(ROOT/"policy"),str(deploy)],env=env,cwd=plan["training_source"],stdout=log,stderr=subprocess.STDOUT))
        begin=time.monotonic()
        while time.monotonic()-begin<1800 and (ROOT/"armed").exists():
            if (base/"result.json").is_file() and (gpu==5 or (ROOT/"policy/gpu5/result.json").is_file()):
                break
            if gpu==6 and procs[-1].poll() is not None:
                break
            if any(p.poll() is not None for p in procs[:n]):
                if not (base/"closing").exists():
                    break
            if (ROOT/"policy"/"failed").exists():
                break
            time.sleep(1)
    finally:
        finish(procs)
        save(base/"release.json",dict(time=time.time(),finished=(base/"result.json").exists(),exits=[p.returncode for p in procs]))
