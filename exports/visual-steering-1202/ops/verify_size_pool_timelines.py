"""Read every stored recovery across its policy/teacher boundary using only public files."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def check(folder, manifest, reader):
    prefix = manifest["prefix_frames"]
    timeline = manifest.get("timeline")
    expected = manifest["frames"] + (prefix if timeline else 0)
    totals = dict(steps=0, policy=0, teacher=0, three_views=0, head_only=0, eligible=0)
    observed = []
    action_hash = hashlib.sha256()
    for t, sample in enumerate(reader(folder, manifest["scene"])):
        phase = "policy" if t < prefix else "teacher"
        if sample["step"] != t or sample["phase"] != phase:
            raise ValueError(f"Phase/index mismatch at {manifest['scene']} {t}")
        state = np.asarray(sample["record"]["observation.state"])
        action = np.asarray(sample["record"]["action"])
        if state.shape != (14,) or action.shape != (14,) or not np.isfinite(state).all() or not np.isfinite(action).all():
            raise ValueError("Incomplete state or action")
        if timeline and t < prefix:
            action_hash.update(action.astype("<f8").tobytes())
            if sample["eligible"] or sample["label"] is not None:
                raise ValueError("Original failed prefix acquired a positive label")
            if sample["has_three_views"]:
                observed.append(t)
        elif not sample["has_three_views"] or not sample["label"]:
            raise ValueError("Incomplete archived labeled observation")
        totals["steps"] += 1
        totals[phase] += 1
        totals["three_views"] += int(sample["has_three_views"])
        totals["head_only"] += int(len(sample["images"])==1)
        totals["eligible"] += int(sample["eligible"])
    if totals["steps"] != expected or totals["policy"] != prefix or totals["eligible"] != sum(b-a for a,b in manifest["spans"]):
        raise ValueError(f"Timeline count mismatch for {manifest['scene']}")
    if timeline and (action_hash.hexdigest()!=timeline["policy_action_sha256"] or observed!=timeline["policy_three_view_steps"]):
        raise ValueError(f"Prefix payload differs from the original execution for {manifest['scene']}")
    return dict(scene=manifest["scene"], seed=manifest["seed"], joined=bool(timeline), **totals)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("--output",type=Path)
    args=cli.parse_args()
    sys.path.insert(0,str(args.folder.resolve()))
    from read_size_pool_snapshot import iter_recovery_steps
    manifest=[r for r in map(json.loads,(args.folder/"manifest.jsonl").read_bytes().splitlines()) if r["pool"]=="recovery"]
    with ThreadPoolExecutor(max_workers=2) as workers:
        rows=list(workers.map(lambda r:check(args.folder,r,iter_recovery_steps),manifest))
    keys=["steps","policy","teacher","three_views","head_only","eligible"]
    answer=dict(episodes=len(rows),joined=sum(r["joined"] for r in rows),totals={k:sum(r[k] for r in rows) for k in keys},rows=rows)
    if args.output:
        args.output.write_text(json.dumps(answer,indent=2)+"\n")
    print(json.dumps({k:v for k,v in answer.items() if k!="rows"}))
