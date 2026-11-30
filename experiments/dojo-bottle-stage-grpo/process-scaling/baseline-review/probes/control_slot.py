"""Stage a separate paired control context on the existing checkpoint dispatcher."""
from pathlib import Path
import json
import shutil
import subprocess
import sys
import tempfile
import importlib.util
here=Path(__file__).resolve().parent
root=here.parent/"dojo-control-pair56"
old=here.parent/"dojo-thread-study56"
sys.path.insert(0,str(root))
queue_dir=root.parent/"dojo-eval-reset56"
sys.path.insert(0,str(queue_dir))

def module_at(name,path):
    path=path.resolve(strict=True)
    module=sys.modules.get(name)
    if module is not None and Path(module.__file__).resolve()==path:
        return module
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    assert Path(module.__file__).resolve()==path
    return module

module_at("trained_pair",queue_dir/"trained_pair.py")
q=module_at("queue_after_checkpoint",queue_dir/"queue_after_checkpoint.py")

def local_queue():
    module_at("ab_runner",root/"ab_runner.py")
    queue=module_at("queue_ab",root/"queue_ab.py")
    assert queue.root.resolve()==root and queue.q is q and str(root) in queue.hook
    assert 'str(study/"control_job.py")' in queue.hook
    return queue

def replace(text,old,new):
    if text.count(old)!=1:raise ValueError("Expected one source anchor: "+old)
    return text.replace(old,new,1)

def stage():
    assert q.plan["gpus"]==[5,6]
    root.mkdir(exist_ok=True)
    if (root/"queued.json").exists():raise RuntimeError("Existing control slot is already queued")
    for name in ("control_job.py","control_measure.py","control_patch.py"):
        dst=root/name
        if (here/name).resolve()!=dst.resolve():shutil.copyfile(here/name,dst)
    PATCH=module_at("control_patch",root/"control_patch.py").PATCH
    import ast
    with tempfile.TemporaryDirectory(prefix="dojo-control-") as td:
        copy=Path(td)/"env/robot_manager/robot_manager.py"
        copy.parent.mkdir(parents=True)
        shutil.copyfile(Path(q.plan["native_repo"])/"env/robot_manager/robot_manager.py",copy)
        subprocess.run(["git","apply","--whitespace=nowarn","-"],input=PATCH.encode(),cwd=td,check=True)
        patched=copy.read_text()
        assert "_CONTROL_STATE_REUSE" in patched
        ast.parse(patched);(root/"robot_manager_control.py").write_text(patched)
    for name in ("ab_runner.py","ab_native.py","policy_ab.py","report_ab.py","queue_ab.py","compare_first.py"):
        body=(old/name).read_text()
        if name=="queue_ab.py":body=replace(body,'str(study/"job.py")','str(study/"control_job.py")')
        if name=="report_ab.py":body=replace(body,'("base","threads32","threads16","repeat32")','("base","control-off","control-on")')
        (root/name).write_text(body)
    for g in (5,6):
        dest=(old/f"g{g}-base").resolve()
        assert (dest/"worker/actions-0.npy").is_file()
        alias=root/f"g{g}-base"
        if not alias.exists():alias.symlink_to(dest,target_is_directory=True)
        assert alias.resolve()==dest
    queue_ab=local_queue()
    setup=queue_ab.stage()
    path=root/"trial_entry.py"
    entry=replace(path.read_text(),"        from ab_native import build, instrument","        from control_measure import activate\n        activate()\n        from ab_native import build, instrument")
    entry=replace(entry,"            instrument(loop)","            instrument(loop)\n            from control_measure import instrument as monitor_targets\n            monitor_targets(loop)")
    queue_ab.replace_file(path,entry)
    return {"summary":"control pair staged","latest":setup["latest"],"queue":str(queue_ab.__file__),"entry":str(path)}

def arrays(a,b):
    if isinstance(a,list):
        if len(a)!=len(b):raise ValueError("Unequal target shape")
        for x,y in zip(a,b):yield from arrays(x,y)
    else:yield abs(a-b)

def results():
    local_queue()
    report_ab=module_at("report_ab",root/"report_ab.py")
    output={"cases":report_ab.collect(root),"cards":{}}
    for g in (5,6):
        paths=[root/f"g{g}-control-{item}" for item in ("off","on")]
        if not all((p/"worker/result.json").is_file() for p in paths):continue
        def load(f):return json.loads(f.read_bytes())
        raw=[load(p/"worker/result.json") for p in paths]
        assert raw[0]["digests"]==raw[1]["digests"] and raw[0]["fixed"]==raw[1]["fixed"]
        fixed=raw[0]["fixed"]
        pairs=list(zip(raw[0]["rows"],raw[1]["rows"]))
        max_diff=0.; n=0; records=0; timing=[]; examples=[]
        for idx in sorted({i//8 for i in fixed}):
            measurements=[load(p/f"worker-eval-p{idx}/control-targets.json") for p in paths]
            before,after=measurements
            timing.append([x["control_s"] for x in measurements])
            assert before["targets"].keys()==after["targets"].keys()
            for k in before["targets"]:
                one,two=(x["targets"][k] for x in measurements)
                assert len(one)==len(two)
                for left,right in zip(one,two):
                    if any(left[f]!=right[f] for f in ("arm","setter","joints","envs")):
                        raise ValueError(f"Target identifier mismatch {g} {idx} {k}")
                    ds=list(arrays(left["value"],right["value"]))
                    if ds:max_diff=max(max_diff,max(ds))
                    n+=len(ds);records+=1
                    if idx==min(x//8 for x in fixed) and k=="101" and left["value"]:
                        examples.append(dict(call=int(k),layout=raw[0]["layouts"][idx*8+left["envs"][0]],
                            arm=left["arm"],setter=left["setter"],joint_ids=left["joints"],
                            off=left["value"][0],on=right["value"][0]))
        ds,ang=report_ab.pose_delta(paths[0],paths[1],raw[0],raw[1]["diffs"])
        images=json.loads(subprocess.check_output([q.plan["python"],"-B",str(root/"compare_first.py"),*[str(p/"worker/first-input.npz") for p in paths]],text=True))
        output["cards"][g]=dict(fixed_identical=sum(x==y for i,(x,y) in enumerate(pairs) if i in fixed),fixed_n=len(fixed),replay_target_values=n,
            target_setters=records,max_abs_target_diff=max_diff if n else None,target_examples=examples,
            devices=before["devices"],control_s_by_fixed_worker=timing,
            closed_off=sum(x["success"] for i,(x,y) in enumerate(pairs) if i not in fixed),closed_on=sum(y["success"] for i,(x,y) in enumerate(pairs) if i not in fixed),
            pose_mm=report_ab.describe(ds),pose_deg=report_ab.describe(ang),images=images)
    output["summary"]={"completed_cards":list(output["cards"])}
    return output

if __name__=="__main__":
    action=sys.argv[1]
    if action=="stage":out=stage()
    elif action=="results":out=results()
    else:
        queue_ab=local_queue()
        out={"arm":queue_ab.arm,"status":queue_ab.status}[action]()
    print(json.dumps(out))
