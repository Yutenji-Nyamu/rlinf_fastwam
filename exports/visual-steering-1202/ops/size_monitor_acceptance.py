"""Validate an actual live recall and a zero-intervention native success."""
import argparse
import json
from pathlib import Path

import numpy as np


def lines(path):
    return [json.loads(item) for item in path.read_text().splitlines()]


def trace(directory):
    result = json.loads((directory / "result.json").read_text())
    monitor = lines(directory / "monitor.jsonl")
    chunks = lines(directory / "chunks.jsonl")
    decisions_file = directory / "interventions.json"
    decisions = json.loads(decisions_file.read_text()) if decisions_file.exists() else []
    acted = []
    for turn in decisions:
        step = turn["step"]
        if not turn["delivered"] or turn["direct"]["choice"] != "correct":
            continue
        event = next(r for r in monitor if r["step"] == step)
        chunk = next(r for r in chunks if r["start"] == step)
        if not event["monitor"]["trigger"] or chunk["end"] <= step:
            raise ValueError(f"Missing causal recall at action {step}")
        if chunk["guidance"] != turn["delivered"] or chunk["instruction"] != turn["instruction"]:
            raise ValueError("The next model request has different guidance")
        with np.load(directory / f"input-{step:04}.npz") as packet:
            actions = packet["actions"]
            if actions.shape != (50, 14) or not np.isfinite(actions).all():
                raise ValueError("Missing predicted action chunk")
            changed_pixels = int(np.any(packet["model_head"] != packet["head"], axis=-1).sum())
            if changed_pixels == 0:
                raise ValueError("The actual model image contains no intervention marks")
        if not (directory / f"alarm-{step}.png").is_file():
            raise ValueError("Missing camera frame at event")
        acted.append(dict(action=step, reason=event["monitor"]["reason"], model=turn["model"],
                          instruction=turn["instruction"], points=chunk["guidance"]["event_points"],
                          marked_pixels=changed_pixels, next_actions_executed=chunk["end"]-step))
    return dict(**result, acted=acted, case=str(directory))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("cases", nargs="+", type=Path)
    args = p.parse_args()
    cases = [trace(path) for path in args.cases]
    if not any(c["acted"] for c in cases):
        raise SystemExit("No observed corrective callback followed by real robot actions")
    if not any(c["native_success"] and c["callbacks"] == 0 for c in cases):
        raise SystemExit("No independent successful episode without recall")
    receipt = dict(ready=True, task="blocks_ranking_size", interval_actions=25,
                   sam="SAM2.1 Tiny v4", cases=cases)
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(receipt, indent=2) + "\n")
    tmp.replace(args.output)
    print(json.dumps(receipt))
