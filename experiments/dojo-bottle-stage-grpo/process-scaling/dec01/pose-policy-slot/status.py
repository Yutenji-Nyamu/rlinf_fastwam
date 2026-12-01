"""Read the closed-loop slot, measured arms and formal 5/6 training progress."""
import json
from pathlib import Path
import time


def load(file):
    return json.loads(file.read_bytes())


home = Path.home()
study = home/"deployment-20261201/dojo-pose-policy56"
formal = home/"deployment-20261130/bottle-stage256-56"
run = Path(load(formal/"plan.json")["run"])
marks = run.glob("*/checkpoints/global_step_*/dojo-complete.json")
out = dict(time=time.time(), latest=max((int(p.parent.name[12:]) for p in marks),default=0))
for name in ("queued","ready","started","released","dispatch-pid","comparison"):
    file = study/(name+".json")
    if file.is_file():
        out[name] = load(file)
out["errors"] = {p.name:p.read_text(errors="replace")[-900:] for p in study.glob("*error*.txt")}
out["arms_finished"] = sorted(p.parents[1].name for p in study.glob("g?-*/worker/result.json"))
out["active_queries"] = {p.parents[1].name: load(p).get("query") for p in study.glob("g?-*/worker/queries.json")}
out["production"] = {}
for gpu in (5,6):
    progress = load(formal/f"native-g{gpu}/progress.json")
    config = load(formal/f"native-g{gpu}.json")
    out["production"][gpu] = dict(width=config["num_envs"], mode=progress.get("mode"), phase=progress.get("phase"),
                                 time=progress.get("time"), steps=max(progress.get("counts") or [0]))
print(json.dumps(out))
