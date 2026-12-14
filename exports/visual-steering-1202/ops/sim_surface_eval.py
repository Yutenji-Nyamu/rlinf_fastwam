"""Offline ablation. Fixed first-frame calibration, never reset a simulator."""
from pathlib import Path
import sys
import subprocess
import traceback

def main(output, previous):
    sys.path.append(str(Path.home()/"deployment-20261130/dojo-kit-reuse56"))
    import sim_trial_queue as s
    from sim_spatial_run import env6
    captured = previous/"DE/spatial/worker"
    trials=[("round59",[]),("budget59",["--link-budgets"])]
    if (output/"assets/textures.json").exists():
        trials.append(("tex59",["--texture"]))
    for name, flags in trials:
        route=output/name/"DE"
        worker=route/"spatial/worker"
        worker.mkdir(parents=True,exist_ok=True)
        for item in ("usd","observations.npz","measurement.json"):
            if not (worker/item).exists():
                (worker/item).symlink_to(captured/item)
        try:
            with (route/"surface.log").open("w") as log:
                subprocess.run([sys.executable,"-Bu",s.OPS/"sim_spatial_render.py",worker,"--refine",*flags],
                               env=env6(),stdout=log,stderr=subprocess.STDOUT,check=True,timeout=200)
            s.dojo_policy(6,route,"refine")
            assert (worker/"refined-policy.json").is_file()
        except Exception:
            (route/"surface.error").write_text(traceback.format_exc())
            traceback.print_exc()

if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
