"""Native Dojo plates -> standalone SpatialRT. No production camera replacement."""
import json
import os
import subprocess
import sys
from pathlib import Path

import sim_trial_queue as suite

UPSTREAM = suite.TRIAL / "SpatialRT-3efb6ca85f67396130b714274e786a7a793dde11"


def env6():
    uuid = suite.read(suite.FORMAL/"native-g6.json")["device_view"]["uuid"]
    return dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, PYTHONPATH=str(UPSTREAM),
                OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")


if __name__ == "__main__":
    folder = Path(sys.argv[1]).resolve()
    sys.path.append(str(Path.home()/"deployment-20261130/dojo-kit-reuse56"))
    case = folder/"DE/spatial"
    if not (case/"worker/observations.npz").exists():
        wall = suite.dojo(case,"DE","spatial",6)
        print("isolated capture wall",wall,flush=True)
    render = suite.OPS/"sim_spatial_render.py"
    if render.is_file():
        subprocess.run([sys.executable,"-uB",render,case/"worker"],env=env6(),check=True,timeout=300)
        suite.dojo_policy(6,folder/"DE","spatial")
