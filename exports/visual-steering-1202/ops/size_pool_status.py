"""Report materialized training views separately from evaluation and unfinished packing."""
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"training"))
from size_pools import OUTPUT, build_manifest, read


def inventory():
    feedback = OUTPUT/"feedback/single-task"
    ready = (feedback/"round-complete.json").is_file()
    pools = build_manifest(OUTPUT/"marked", feedback=[feedback] if ready else [])
    counts = {}
    for key, rows in pools.items():
        scenes = [row["scene"] for row in rows]
        counts[key] = dict(trajectories=len(rows),
                           eligible_starts=sum(b-a for row in rows for a,b in row["spans"]),
                           official=sum(s.startswith("official-") for s in scenes),
                           previous_collection=sum(s.startswith("policy-") for s in scenes),
                           from_formal_feedback=sum(s.startswith("size-") for s in scenes))
    progress = feedback/"progress.json"
    base = OUTPUT/"evaluation96/base/formal"
    loaded = {row["scene"] for rows in pools.values() for row in rows}
    base_scenes = set()
    for catalogue in (OUTPUT/"feedback").glob("*/inputs.json"):
        batch = read(catalogue)
        if batch.get("root") == str(base):
            base_scenes.update(row["scene"] for row in batch["items"])
    pair = read(base/"paired.json")
    measurements = sum(pair["native_success"].values())
    return dict(time=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
                pools=counts, distinct_trajectories=len(loaded),
                initial_base=dict(total_executions=pair["n"]*2, successes=measurements,
                                  failures=pair["n"]*2-measurements, admitted=len(base_scenes & loaded),
                                  purpose="held-out base comparison"),
                single_task_feedback_complete=ready,
                feedback_packed_so_far=read(progress)["pool_counts"] if progress.is_file() else {})


if __name__ == "__main__":
    out = OUTPUT/"pool-inventory.json"
    tmp = out.with_suffix(".partial")
    tmp.write_text(json.dumps(inventory(), indent=2)+"\n")
    tmp.replace(out)
