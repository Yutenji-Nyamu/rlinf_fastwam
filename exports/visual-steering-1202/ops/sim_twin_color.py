"""Compare a three-camera calibration and material fallback on the same recorded states."""
from pathlib import Path
import sys
import sim_trial_queue as s
from sim_spatial_run import env6

def benchmark(root):
    out=root/"colour"
    out.mkdir(exist_ok=True)
    for f in (root/"rt").iterdir():
        if f.name in ("geo.npz","capture.json") or (f.name.startswith("f") and f.name[1:-4].isdigit()) or f.name.startswith("shared-"):
            if not (out/f.name).exists():(out/f.name).symlink_to(f)
    scene=env6()
    scene.update(CUDA_VISIBLE_DEVICES=s.read(s.FORMAL/'native-g5.json')['device_view']['uuid'])
    env=s.environment(5)
    env["PYTHONPATH"]+=":"+str(s.B/"ops")
    for name,py,launch in [("render",sys.executable,scene),("predict",s.setting('--pi05-python'),env)]:
        s.bound([py,'-Bu',s.OPS/'sim_twin_rt.py',name,out,'--colour'],launch,s.B/'rpent',out/(name+".log"),410,5)
