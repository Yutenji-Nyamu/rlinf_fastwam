"""Fallback peak-device sampling, separate from the simulator and its supervisor."""
import json
import subprocess
import time
from pathlib import Path
root=Path(__file__).resolve().parent
now=time.monotonic()
with (root/"vram.jsonl").open("x") as fh:
    while time.monotonic()-now<2000 and not all((root/f"gpu{gpu}/released.json").exists() for gpu in (5,6)):
        try:
            result=subprocess.run(["nvidia-smi","-i","5,6","--query-gpu=index,memory.used","--format=csv,noheader,nounits"],text=True,capture_output=True,timeout=3)
            rows=[tuple(map(int,l.split(","))) for l in result.stdout.splitlines()]
            if rows:
                fh.write(json.dumps({"time":time.time(),"cards":dict(rows)})+"\n")
                fh.flush()
        except (ValueError,subprocess.TimeoutExpired,OSError):
            pass
        time.sleep(4)
