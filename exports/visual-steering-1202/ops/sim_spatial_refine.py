"""Three-camera test on real native RGBD, kept outside the evaluator."""
import sys, subprocess
from pathlib import Path
import sim_trial_queue as suite
from sim_spatial_run import env6

if __name__ == "__main__":
    folder=Path(sys.argv[1])
    sys.path.append(str(Path.home()/"deployment-20261130/dojo-kit-reuse56"))
    case=folder/"DE/spatial"
    worker=case/"worker"
    if not (worker/"observations.npz").exists():
        wall=suite.dojo(case,"DE","zbuffer",6)
        print("diagnostic capture seconds",wall,flush=True)
    subprocess.run([sys.executable,"-uB",suite.OPS/"sim_spatial_render.py",worker,"--refine"],
                   env=env6(),timeout=300,check=True)
    suite.dojo_policy(6,folder/"DE","refine")
