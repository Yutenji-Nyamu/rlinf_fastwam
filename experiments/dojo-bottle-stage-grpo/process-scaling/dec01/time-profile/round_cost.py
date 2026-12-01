"""Time a saved 256-episode update from existing Dojo logs. Read-only, CPU-only."""

import argparse
import json
from collections import Counter
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open("rb") as stream:
        return [json.loads(line) for line in stream if line.rstrip().endswith(b"}")]


def saved_round(deployment, target):
    plan = read(deployment / "plan.json")
    run = Path(plan["run"])
    candidates = list(run.glob(f"*/checkpoints/global_step_{target}/dojo-complete.json"))
    if len(candidates) != 1:
        raise ValueError(f"Expected one complete checkpoint for round {target}, found {len(candidates)}")
    receipt = read(candidates[0])
    end = receipt["time"]
    selected = []
    pose = {}
    success = 0
    total_actions = 0
    for gpu in (5, 6):
        directory = deployment / f"native-g{gpu}"
        timing = [row for row in rows(directory / "timing.jsonl")
                  if row.get("mode") == "train" and row.get("event") == "wave_complete" and row["time"] <= end]
        pair = sorted(timing, key=lambda r: r["time"])[-2:]
        if len(pair) != 2 or any(w.get("lanes_per_process") != [16] * 4 for w in pair):
            raise ValueError("Round profile requires two 64-lane waves per card")
        episodes = {row["time"]: row["rows"] for row in rows(directory / "completed-waves.jsonl")
                    if row.get("mode") == "train"}
        for wave in pair:
            batch = episodes[wave["time"]]
            if len(batch) != 64:
                raise ValueError("Incomplete wave")
            success += sum(bool(ep["success"]) for ep in batch)
            total_actions += sum(ep["actions"] for ep in batch)
        counters = Counter()
        for shard in range(4):
            records = rows(deployment / f"native-g{gpu}-p{shard}" / "timing.jsonl")
            for wave in pair:
                start = wave["time"] - wave["seconds_with_startup"]
                matched = [row["pose_writeback"] for row in records if row.get("mode") == "train"
                           and row.get("pose_writeback") and start < row["time"] <= wave["time"]]
                if len(matched) == 1:
                    counters.update({k: matched[0][k] for k in ("actions", "physics_steps", "position_writes")})
                    counters["shard_waves"] += 1
        if counters:
            pose[gpu] = dict(counters)
        selected.append(pair)

    parts = Counter()
    for wave_pair in zip(*selected):
        w = max(wave_pair, key=lambda record: record["time"])
        ops = w["timed_operations"]
        parts["startup"] += w["seconds_with_startup"] - w["reset_wall_s"] - w["rollout_seconds"]
        parts["reset"] += w["reset_wall_s"]
        parts["physics"] += ops["physics"]
        parts["reward"] += ops["reward"]
        parts["control"] += w["action_seconds"] - ops["physics"] - ops["reward"]
        parts["render"] += ops["render"]
    start = min(waves[0]["time"] - waves[0]["seconds_with_startup"] for waves in selected)
    last_wave = max(waves[-1]["time"] for waves in selected)
    return dict(round=target, episodes=256, successful=success, executed_actions=total_actions,
                first_wave_to_checkpoint_s=round(end - start, 2), first_to_last_wave_s=round(last_wave - start, 2),
                last_wave_to_checkpoint_s=round(end - last_wave, 2),
                component_s={name: round(s, 2) for name, s in parts.items()}, pose=pose)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("deployment", type=Path)
    parser.add_argument("--round", type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(saved_round(args.deployment, args.round), ensure_ascii=False))
