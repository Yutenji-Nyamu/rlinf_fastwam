"""Report materialized training views separately from evaluation and unfinished packing."""
from datetime import datetime, timezone, timedelta
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"training"))
from size_pools import OUTPUT, build_manifest, read


def inventory():
    first = OUTPUT/"feedback/base"
    sort = OUTPUT/"training/action-expert-raw"
    selected = sort/"selected-through-5000.json"
    if not selected.exists():
        selected=sort/"selected-by-loss.json"
    label = f"single-task-action-expert-{read(selected)['step']}" if selected.exists() else "single-task-action-expert"
    feedback = OUTPUT/"feedback"/label
    rounds=OUTPUT/'feedback'
    labels=['base',label,*(f'prompt-task-{n}' for n in (8,16,32))]
    for result in (OUTPUT/'evaluation96').glob('*/formal/A'):
        candidate=result.parents[1].name
        if candidate.startswith(('single-task-action-expert-', 'prompt-task-')) and candidate not in labels:
            labels.append(candidate)
    for stage in (2,1):
        manifest=rounds/f'round-{stage}-sources.json'
        if manifest.is_file():
            labels=read(manifest)['feedback_labels']
            break
    sealed=[rounds/name for name in labels if (rounds/name/'round-complete.json').is_file()]
    ready=len(sealed)==len(labels)
    pools = build_manifest(OUTPUT/"marked", feedback=sealed)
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
    catalogue = read(first/"inputs.json")["items"] if (first/"inputs.json").is_file() else []
    outcomes=Counter()
    packed={"raw":0,"marked":0,"recovery":0}
    samples=[]
    attempted=0
    native=0
    for item in catalogue:
        case=first.parent/"cases"/item["scene"]
        if not item["success"]:
            attempted+=any(case.glob("attempt-*/entry.json"))
            native+=any(case.glob("attempt-*/native-success.json"))
        receipt=case/"feedback.json"
        if receipt.is_file():
            result=read(receipt)
            outcomes[result["status"]]+=1
            for key,row in result.get("pools",{}).items():
                packed[key]+=1
                if key=="recovery" and len(samples)<3:
                    samples.append(dict(seed=row["seed"],prefix=row["prefix_frames"],
                                actions=sum(b-a for a,b in row["spans"]),native_success=row["native_success"]))
    return dict(time=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
                pools=counts, distinct_trajectories=len(loaded),
                initial_base=dict(total_executions=pair["n"]*2, successes=measurements,
                                  failures=pair["n"]*2-measurements, admitted=len(base_scenes & loaded),
                                  unique_success=sum(row["success"] for row in catalogue),
                                  teacher_entries=sum(not row["success"] for row in catalogue),
                                  teacher_started=attempted, teacher_native_success=native,
                                  outcomes=dict(outcomes),
                                  packed=packed, recovered_examples=samples, sealed=first in sealed,
                                  purpose="base evaluation reused for later guidance training"),
                single_task_feedback_complete=ready,
                feedback_packed_so_far=read(progress)["pool_counts"] if progress.is_file() else {})


if __name__ == "__main__":
    out = OUTPUT/"pool-inventory.json"
    tmp = out.with_suffix(".partial")
    tmp.write_text(json.dumps(inventory(), indent=2)+"\n")
    tmp.replace(out)
