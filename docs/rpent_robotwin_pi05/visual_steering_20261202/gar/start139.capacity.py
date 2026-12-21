"""How much can exact object-model matches remove under the observed scheduling? Linux, original volume."""
import json
from pathlib import Path
import statistics as st
import sys

from timing135 import birth


def estimate(selection, bank):
    manifest = json.loads(bank.read_bytes())
    seeds = manifest["seeds"]
    assert len(set(seeds)) == 192
    models = [manifest["by_seed"][str(seed)]["episode_info"]["{A}"] for seed in seeds]
    repeated = [value in models[i//96*96+i%8:i:8] for i, value in enumerate(models)]
    counts = [[sum(repeated[start+i:start+96:8]) for i in range(8)] for start in (0,96)]
    rows = []
    for spec in json.loads((selection/"candidates.json").read_bytes()):
        path = selection/"rollouts"/spec["label"]/"formal/A"
        difference = total = 0.
        for n in range(2):
            old, new = [], []
            for card in (5, 6):
                wave = sorted(path.glob(f"wave-*-g{card}.json"))[n]
                receipt = json.loads(wave.read_bytes())
                assert receipt["lanes"] == 4 and not receipt["code"] and not receipt["invalid"]
                positions = list(range(96*n+card-5, 96*(n+1), 2))
                assert receipt["completed"] == [seeds[i] for i in positions]
                folders = [path/f"seed-{seeds[i]}" for i in positions]
                starts = birth(folders)
                stops = [(p/"initial.json").stat().st_mtime for p in folders]
                for lane in range(4):
                    idx = range(lane, 48, 4)
                    # Artificially make repeated-model setups free, keeping launch offsets,
                    # all other durations and inter-scene gaps fixed.
                    assert all(stops[j] > starts[j] for j in idx)
                    assert all(starts[j+4] >= stops[j]-.005 for j in idx[:-1])
                    saved = sum(stops[j]-starts[j] for j in idx if repeated[positions[j]])
                    old.append(stops[idx[-1]])
                    new.append(stops[idx[-1]]-saved)
                    total += saved
            difference += max(old)-max(new)
        rows.append(dict(step=spec["step"],budget=spec["budget"],worker_sum_s=round(total,3),
                         time_to_all_ready_saved_s=round(difference,3)))
    assert len(rows) == 15
    means = [round(st.mean(r["time_to_all_ready_saved_s"] for r in block),3)
             for block in (rows[:5],rows[5:],rows)]
    return dict(models=len(set(models)), within_lane_repeats=sum(repeated), counts=counts,
                assumption="Set the entire matched reset cost to zero, keep other times fixed. No lock or policy feedback.",
                first5_last10_all_s=means, rows=rows)


if __name__ == "__main__":
    print(json.dumps(estimate(*map(Path,sys.argv[1:])), indent=2))
