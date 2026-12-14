"""Run the fixed acceleration experiments serially within a granted GPU slot."""
from pathlib import Path
import subprocess
import sys
import time
import traceback

if __name__ == "__main__":
    directory = Path(sys.argv[1]).resolve()
    code = Path(__file__).resolve().parent
    previous = directory.parent / "profile58"
    def launch(what, args, timeout):
        print(time.ctime(), "starting", what,flush=True)
        try:
            subprocess.run([sys.executable,"-Bu",code/what,*args],check=True,timeout=timeout)
        except Exception:
            (directory/(what+".error")).write_text(traceback.format_exc())
            traceback.print_exc()
        print(time.ctime(), "finished", what,flush=True)
    launch("sim_engine_test.py",[directory,previous],1050)
    # Only the named benchmarks can extend this reservation.
    for entry,limit in [("sim_native_width.py",2300),("sim_surface_eval.py",800),("sim_dojo_width.py",2100)]:
        if (directory/(entry+".ready")).exists():
            launch(entry,[directory,previous],limit)
