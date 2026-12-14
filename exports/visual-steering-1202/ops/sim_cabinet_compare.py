"""After a complete SFT checkpoint, run independent fixed-action simulation comparisons."""
import sys
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess
import traceback

import sim_trial_queue as suite


def run(folder):
    sys.path.append(str(Path.home()/"deployment-20261130/dojo-kit-reuse56"))
    def measure(route):
        started = time.time()
        data = suite.series(route, folder)
        suite.save(folder/(route+".json"),dict(task="put_object_cabinet",start=started,
                                                stop=time.time(),cases=data))
        if route == "TG":
            # The Isaac recorder and standalone CUDA runner use physical card 6 only.
            script = suite.OPS / "sim_spatial_run.py"
            if script.is_file():
                with (folder/"spatial.log").open("ab") as log:
                    subprocess.run([sys.executable,"-uB",script,folder],cwd=suite.B,
                                   timeout=780,stdout=log,stderr=subprocess.STDOUT,check=True)
        return data

    with ThreadPoolExecutor(2) as workers:
        tasks = {route:workers.submit(measure,route) for route in ("TE","TG")}
        for route,task in tasks.items():
            try:
                task.result()
            except Exception:
                (folder/f"{route}-exception.txt").write_text(traceback.format_exc())


if __name__ == "__main__":
    run(Path(sys.argv[1]))
