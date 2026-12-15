"""Prioritized diagnostics after both independent cold-process waves."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import importlib, os, sys, time, traceback
import sim_trial_queue as s
from sim_spatial_run import env6

def cabinet(root):
    out=root/"rt"
    out.mkdir(exist_ok=True)
    env=s.environment(5)
    env["PYTHONPATH"]+=":"+str(s.B/"ops")
    scene=env6()
    scene.update(CUDA_VISIBLE_DEVICES=s.read(s.FORMAL/'native-g5.json')['device_view']['uuid'])
    def launch(py,cmd,label,extra=()):
        print(time.ctime(),"drawer RT",label,flush=True)
        s.bound([py,'-Bu',s.OPS/'sim_twin_rt.py',cmd,out,*extra],scene if cmd=="render" else env,
                s.B/'rpent',out/(label+".log"),410,5)
    if not (out/"capture.json").exists():launch(s.AP,'capture','capture')
    if not (out/"compact.npz").exists():launch(sys.executable,'render','compact')
    if not (out/"fine.npz").exists():
        try:launch(sys.executable,'render','fine',('--high',))
        except Exception:traceback.print_exc()
    launch(s.setting('--pi05-python'),'predict','predict')

def experiments(root,run):
    importlib.reload(s)
    def once(name,fn):
        try:
            fn()
            print(time.ctime(),name,"done",flush=True)
        except Exception:
            (root/(name+".error")).write_text(traceback.format_exc())
            traceback.print_exc()
    def left():
        once("drawer-rt",lambda:cabinet(root))
        if (root/"src/sim_first_frame.py").exists():
            from sim_first_frame import check
            once("first_frame",lambda:check(root))
    def right():
        if (root/"shadow/DE/spatial/worker/spatial-lod.npz").is_file():
            once("dojo-rt",lambda:s.dojo_policy(6,root/"shadow/DE","refine"))
        for key in ("unpaced","threads4"):
            run("DG",root,key)
    with ThreadPoolExecutor(2)as pool:
        jobs=[pool.submit(f)for f in (left,right)]
        for j in jobs:j.result()
    if (root/"retry-drawer").exists():
        once("retry",lambda:cabinet(root))
