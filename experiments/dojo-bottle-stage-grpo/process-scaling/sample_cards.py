"""Board-wide VRAM/utilization, outside the simulator device namespace."""
import json, os, subprocess, time
from pathlib import Path
root=Path(os.environ.get("DOJO_SCALING_DIR",Path(__file__).resolve().parent))
with (root/"vram.jsonl").open("a") as out:
    while (root/"armed").exists() and not all((root/f"gpu{g}/released.json").exists() for g in (5,6)):
        try:
            rows=subprocess.check_output(["nvidia-smi","-i","5,6","--query-gpu=index,memory.used,memory.total,utilization.gpu","--format=csv,noheader,nounits"],text=True,timeout=5)
            cards={r[0]:r[1:] for r in (list(map(int,s.split(","))) for s in rows.splitlines())}
            out.write(json.dumps({"time":time.time(),"cards":cards})+"\n")
            out.flush()
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
        time.sleep(3)
