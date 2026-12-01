"""Compare stage arrival and stage duration within the same eight-way layout group."""
import json
from pathlib import Path
from statistics import mean, median


def load_groups(directory, rounds):
    for card in (5, 6):
        path = directory / f"native-g{card}" / "completed-waves.jsonl"
        with path.open() as stream:
            waves = sorted((w for w in map(json.loads, stream) if w["mode"] == "train"),
                           key=lambda w: w["time"])
        n = 0
        for wave in waves:
            rows = wave["rows"]
            if len(rows) % 8:
                raise ValueError("Incomplete layout group")
            for i in range(0, len(rows), 8):
                group = rows[i:i + 8]
                if len({row["layout"] for row in group}) != 1:
                    raise ValueError("Different layouts in a group")
                yield group
                n += len(group)
            if n >= 128 * rounds:
                break
        if n != 128 * rounds:
            raise ValueError("Window does not end on a complete rollout wave")


def compare(groups, k, elapsed):
    rates = []
    spans = []
    for group in groups:
        pairs = []
        for row in group:
            stamps = row["first_bottle_steps"]
            if k < 3:
                if row["bottles"] < k + 1:
                    continue
                end = stamps[k]
            elif row["success"]:
                end = row["actions"]
            else:
                continue
            start = stamps[k - 1] if k else 0
            if k and ((start + 49) // 50) * 50 >= end:
                # No decision chunk started in this stage.
                continue
            pairs.append((end - start if elapsed else end, int(row["success"])))
        if len(pairs) < 2:
            continue
        times, wins = zip(*pairs)
        if min(times) == max(times):
            continue
        rates.append([mean(w for t,w in pairs if t==min(times)), mean(wins),
                      mean(w for t,w in pairs if t==max(times))])
        spans.append(max(times) - min(times))
    return dict(groups=len(rates), earliest=mean(r[0] for r in rates),
                uniform=mean(r[1] for r in rates), latest=mean(r[2] for r in rates),
                median_within_group_spread=median(spans))


if __name__ == "__main__":
    source = Path.home() / "deployment-20261130/bottle-stage256-56"
    groups = list(load_groups(source, 40))
    print(json.dumps(dict(rounds=40, layouts_groups=len(groups), episodes=8*len(groups),
                          by_stage=[dict(stage=k+1, arrival=compare(groups,k,False),
                                    duration=compare(groups,k,True)) for k in range(4)])))
