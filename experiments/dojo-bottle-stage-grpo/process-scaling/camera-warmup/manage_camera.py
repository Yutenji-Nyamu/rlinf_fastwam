"""Prepare the two-card study and change only the selected training job if accepted."""
import base64
import json
import os
from pathlib import Path
import sys
import time
from camera_config import setup_module, with_camera_setting

root = Path(__file__).resolve().parent
old = root.parent/"dojo-settling56"
ab = root.parent/"dojo-planner-stage-ab56"
sys.path.append(str(root.parent/"dojo-eval-reset56"))
import queue_after_checkpoint as q

def read(path):
    return json.loads(path.read_bytes())

def write(path, value):
    tmp = path.with_name(path.name+".warmup-new")
    tmp.write_text(value)
    if path.exists():
        os.chmod(tmp,path.stat().st_mode)
    tmp.replace(path)

def change(body, old, new):
    if body.count(old) != 1:
        raise ValueError("Missing unique source anchor: " + old[:100])
    return body.replace(old,new,1)

def stage():
    assert q.plan["gpus"]==[5,6] and q.src==q.formal/"source/tools/dojo_grpo"
    evaluator = Path(q.plan["native_repo"])/"src/eval_client/eval_env.py"
    camera = setup_module(evaluator.read_text())
    compile(camera,str(evaluator),"exec")
    write(root/"camera_warmup.py",camera)
    for name in ("ab_runner.py","ab_native.py","policy_ab.py","report_ab.py","queue_ab.py"):
        body=(ab/name).read_text()
        if name=="queue_ab.py":
            body=change(body, 'str(study/"ab_runner.py")', 'str(study/"camera_job.py")')
        if name=="ab_runner.py":
            anchor='        save(box/"config.json",cfg)'
            body=change(body,anchor,'        cfg["eval_reset_camera_stride"] = 20 if variant=="fast10" else 5\n'+anchor)
        if name=="report_ab.py":
            body=change(body,'("base","repeat","planner-off","tree-off")','("base","repeat","fast10")')
        if name=="policy_ab.py":
            anchor="            executed=proposed.copy()"
            body=change(body,anchor,anchor+'''
            if i==0:
                views=(obs["main_images"],obs["wrist_images"][:,0],obs["wrist_images"][:,1])
                pixels=[v.reshape(len(lanes),-1) for v in views]
                dump(box/"first-cameras.json",dict(mean=np.stack([v.mean(1) for v in pixels],axis=1).tolist(),std=np.stack([v.std(1) for v in pixels],axis=1).tolist()))
                np.savez(box/"first-input.npz",main=obs["main_images"][fixed],wrist=obs["wrist_images"][fixed],state=obs["states"],actions=proposed[fixed])
''')
        compile(body,str(root/name),"exec")
        write(root/name,body)
    for gpu in (5,6):
        previous=old/f"g{gpu}-base"
        assert (previous/"worker/result.json").is_file() and (previous/"worker/actions-0.npy").is_file()
        link=root/previous.name
        if not link.exists():link.symlink_to(previous,target_is_directory=True)
        assert link.resolve()==previous.resolve()
    import queue_ab
    stage_result=queue_ab.stage()
    path=root/"trial_entry.py"
    entry=with_camera_setting(path.read_text())
    entry=change(entry,"            instrument(loop)","            from camera_probe import install\n            install(loop)\n            instrument(loop)")
    queue_ab.replace_file(path,entry)
    from camera_probe import install
    for filename in ("camera_job.py","camera_probe.py","camera_config.py","camera_warmup.py","trial_entry.py"):
        compile((root/filename).read_text(),filename,"exec")
    # Check the exact installed native function with clocks before handing off GPUs.
    from camera_probe import instrumented_source
    layout_src=(Path(q.plan["native_repo"])/"env/scene_manager/layout_manager.py").read_text()
    import ast
    from textwrap import dedent
    fn=next(n for n in ast.walk(ast.parse(layout_src)) if isinstance(n,ast.FunctionDef) and n.name=="check_layout_stability")
    body=dedent("\n".join(layout_src.splitlines()[fn.lineno-1:fn.end_lineno]))
    compile(instrumented_source(body),str(evaluator),"exec")
    return dict(latest=stage_result["latest"],recipe="same native setup, camera stride 5 vs 20",stage=True)

def status():
    import queue_ab
    return queue_ab.status()

def measure():
    import report_ab
    result=report_ab.collect(root)
    data=dict(status=status(),results=result, shards={}, episodes={}, frames={}, cameras={}, fresh_pair={},physics={})
    for gpu in (5,6):
        for mode in ("repeat","fast10","base"):
            case=root/f"g{gpu}-{mode}";box=case/"worker";key=case.name
            for f in sorted(case.glob("worker-eval-p*/camera-timing.json")):
                data["shards"][key+"/"+f.parent.name]=read(f)
            profile=case/"worker-eval-p1"/"physics-sample.json"
            if profile.is_file():data["physics"][key]=read(profile)
            f=box/"result.json"
            if f.is_file():
                r=read(f)
                data["episodes"][key]={k:r[k] for k in ("layouts","fixed","rows","diffs")}
            if (box/"first-cameras.json").is_file():data["cameras"][key]=read(box/"first-cameras.json")
            if gpu==5 and (box/"cameras-q0.jpg").is_file():
                data["frames"][key]=base64.b64encode((box/"cameras-q0.jpg").read_bytes()).decode()
        fresh=root/f"g{gpu}-repeat"/"worker"/"first-input.npz"
        fast=root/f"g{gpu}-fast10"/"worker"/"first-input.npz"
        if fresh.is_file() and fast.is_file():
            try:
                import numpy as np
            except ImportError:
                import subprocess
                output=subprocess.check_output([q.plan["python"],"-B",str(root/"compare_first.py"),str(fresh),str(fast)],text=True)
                data["fresh_pair"][str(gpu)]=json.loads(output)
            else:
                from compare_first import compare
                data["fresh_pair"][str(gpu)]=compare(fresh,fast)
    return data

def apply(rollback=False):
    import queue_ab
    routes=q.actual_routes()
    assert q.plan["gpus"]==[5,6] and q.src==q.formal/"source/tools/dojo_grpo"
    paths={Path(p).resolve() for p in routes["config"].values()}|{(q.formal/f"native-g{g}.json").resolve() for g in (5,6)}
    configurations={p:read(p) for p in paths}
    assert all(c["task"]=="put_bottles_into_dustbin" and c["gpu"] in (5,6) and c["fresh_process_per_wave"] and c["device_view"]["uuid"] for c in configurations.values())
    if not rollback:
        assert all((root/f"g{g}-{m}/worker/result.json").is_file() for g in (5,6) for m in ("fast10","repeat"))
        path=q.src/"native_entry.py"
        before=path.read_text()
        after=with_camera_setting(before)
        if before!=after:
            write(root/"native_before_camera.py",before)
            write(q.src/"camera_warmup.py",(root/"camera_warmup.py").read_text())
            queue_ab.replace_file(path,after)
    for p,c in configurations.items():
        if rollback:c.pop("train_reset_camera_stride",None)
        else:c["train_reset_camera_stride"]=20
        write(p,json.dumps(c,indent=2)+"\n")
    receipt=dict(time=time.time(),completed=queue_ab.latest(),training_captures=40 if rollback else 10, eval_captures=40)
    write(root/("rollback.json" if rollback else "applied.json"),json.dumps(receipt))
    return dict(applied=receipt)

def diagnose():
    d=status()
    d["native_module"]=(root/"camera_warmup.py").read_text()
    d["effective"]={}
    d["recent_work"]={}
    for g in (5,6):
        native=q.formal/f"native-g{g}"
        p=read(native/"progress.json")
        logs=[]
        for i in range(4):
            logfile=q.formal/f"native-g{g}-p{i}/simulator.log"
            if logfile.exists():
                hits=[line.strip() for line in logfile.read_text(errors="replace").splitlines() if "reset camera stride=" in line]
                logs.append(hits[-1] if hits else None)
        d["effective"][g]=dict(phase=p.get("phase"),mode=p.get("mode"),max_step=max(p.get("counts") or [0]),workers=logs)
        waves=[json.loads(line) for line in (native/"completed-waves.jsonl").read_text().splitlines()[-24:] if line.endswith("}")]
        d["recent_work"][g]=[dict(time=w["time"],n=len(w["rows"]),actions=sum(v["actions"] for v in w["rows"]),
            max_steps=max(v["actions"] for v in w["rows"]),at_limit=sum(v["actions"]==700 for v in w["rows"]))
            for w in waves if w["mode"]=="train"]
    return d

if __name__=="__main__":
    command=sys.argv[1]
    if command=="arm":
        import queue_ab
        out=queue_ab.arm()
    else:
        out={"stage":stage,"measure":measure,"status":status,"apply":apply,"rollback":lambda:apply(True),"diagnose":diagnose}[command]()
    print(json.dumps(out))
