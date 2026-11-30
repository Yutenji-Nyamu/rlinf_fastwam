"""Checkpoint handoff to an isolated 32/16/32 comparison. No production setting is changed here."""
import json
import sys
import subprocess
from pathlib import Path
root = Path(__file__).resolve().parent
cam = root.parent/"dojo-camera-warmup56"
ab = root.parent/"dojo-planner-stage-ab56"
sys.path.append(str(root.parent/"dojo-eval-reset56"))
import queue_after_checkpoint as q

def replace(text, before, after):
    if text.count(before)!=1:
        raise ValueError("Expected one deployed line: "+before[:90])
    return text.replace(before,after,1)

def stage():
    assert q.plan["gpus"]==[5,6] and q.src==q.formal/"source/tools/dojo_grpo"
    for name in ("ab_runner.py","ab_native.py","policy_ab.py","report_ab.py","queue_ab.py","compare_first.py","camera_probe.py"):
        src = (ab if name in ("report_ab.py","queue_ab.py") else cam)/name
        body=src.read_text()
        if name=="ab_runner.py":
            body=replace(body,'20 if variant=="fast10" else 5','20')
            anchor='    if variant=="tree-off":'
            body=replace(body,anchor,'    if variant=="threads16":\n        argv[argv.index("--kit_args")+1] += " --/plugins/carb.tasking.plugin/threadCount=16 --/plugins/omni.tbb.globalcontrol/maxThreadCount=16"\n'+anchor)
        if name=="queue_ab.py":
            body=replace(body,'str(study/"ab_runner.py")','str(study/"job.py")')
        if name=="report_ab.py":
            body=replace(body,'("base","repeat","planner-off","tree-off")','("base","threads32","threads16","repeat32")')
        compile(body,name,"exec")
        (root/name).write_text(body)
    for g in (5,6):
        base=(cam/f"g{g}-base").resolve()
        assert (base/"worker/actions-0.npy").is_file()
        link=root/f"g{g}-base"
        if not link.exists():link.symlink_to(base,target_is_directory=True)
        assert link.resolve()==base
    import queue_ab
    rec=queue_ab.stage()
    path=root/"trial_entry.py"
    entry=replace(path.read_text(),"            instrument(loop)","            instrument(loop)\n            from physics_probe import install\n            install(loop)")
    queue_ab.replace_file(path,entry)
    shards=(q.src/"native_shards.py").read_text()
    anchor='    argv[pos] = " ".join(opts+'
    probe='    if os.environ.get("DOJO_AB_VARIANT")=="repeat32" and cfg["gpu"]==6 and index==1:\n        opts.extend(["--enable","omni.kit.profiler.tracy","--/profiler/enabled=true","--/app/profilerBackend=tracy","--/app/profileFromStart=true","--/app/profilerMask=1"])\n'
    queue_ab.replace_file(root/"native_shards.py",replace(shards,anchor,probe+anchor))
    return dict(summary="staged",latest=rec["latest"])

def results():
    import report_ab
    from ab_runner import read
    data=dict(cases=report_ab.collect(root),pairs={},trial_settings={},cpu_profiles={},tracing={})
    for g in (5,6):
        for m in ("threads32","threads16","repeat32"):
            b=root/f"g{g}-{m}"
            data["trial_settings"][b.name]=[read(x) for x in sorted(b.glob("worker-eval-p*/thread-settings.json"))]
            profile=b/"worker-eval-p1/physics-sample.json"
            if profile.is_file():data["cpu_profiles"][b.name]=read(profile)
            for f in ("kineto-status.json","tracy-port.json","capture.log"):
                p=profile.parent/f
                if p.exists():
                    data["tracing"][f]=read(p) if f.endswith(".json") else p.read_text(errors="replace")[-500:]
            if m=="threads32":continue
            first=root/f"g{g}-threads32"
            if not (first/"worker/result.json").is_file() or not (b/"worker/result.json").is_file():continue
            a,bres=(read(z/"worker/result.json") for z in (first,b))
            assert a["digests"]==bres["digests"] and a["fixed"]==bres["fixed"]
            fset=set(a["fixed"])
            matched=[(aa,bb) for i,(aa,bb) in enumerate(zip(a["rows"],bres["rows"])) if i in fset]
            ds,ang=report_ab.pose_delta(first,b,a,bres["diffs"])
            out=dict(same_fixed=sum(x==y for x,y in matched),fixed_n=len(matched),fixed_first=matched,pose_mm=report_ab.describe(ds),pose_deg=report_ab.describe(ang))
            p1,p2=first/"worker/first-input.npz",b/"worker/first-input.npz"
            if p1.exists() and p2.exists():
                out["images"]=json.loads(subprocess.check_output([q.plan["python"],"-B",str(root/"compare_first.py"),str(p1),str(p2)]))
            data["pairs"][f"{g}-{m}"]=out
    data["summary"]=list(data["cases"])
    return data

def production():
    import queue_ab
    out=queue_ab.status()
    for g in (5,6):
        p=q.formal/f"native-g{g}/progress.json"
        if p.is_file():
            prog=json.loads(p.read_bytes())
            out[f"gpu{g}"]={k:prog.get(k) for k in ("phase","mode","time","counts","processes")}
    out["summary"]={k:v for k,v in out.items() if k in ("ready","released","latest","gpu5","gpu6")}
    return out

if __name__=="__main__":
    action=sys.argv[1]
    # The queue owner exposes stage/arm. Once the thread study is complete,
    # its next study is the isolated PhysX velocity A/B following CP66 control.
    if action in ("stage", "arm") and (root/"released.json").is_file():
        import velocity_slot
        out=velocity_slot.stage(root.parent) if action=="stage" else velocity_slot.arm(root.parent)
    elif action=="stage":out=stage()
    elif action=="arm":
        import queue_ab
        out=queue_ab.arm()
    elif action in ("status","production","config"):out=production()
    elif action=="trace":
        from trace_summary import summarize
        out=summarize(root)
    else:out=results()
    print(json.dumps(out,default=str))
