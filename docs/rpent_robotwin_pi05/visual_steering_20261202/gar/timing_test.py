"""Predict one event on a held-out episode from previous demonstration intervals."""
from pathlib import Path
from statistics import median
from math import ceil
import json

def measure(events):
    scans = []
    for target in range(5):
        for start in ([-1, target - 1] if target else [-1]):
            delays = [row[target] - (row[start] if start >= 0 else 0) for row in events]
            errs = sorted(abs(x - median(delays[:i] + delays[i+1:])) for i, x in enumerate(delays))
            scans.append(dict(event=target, relative_to=start, mae=sum(errs)/len(errs),
                              within2=sum(x <= 2 for x in errs),
                              p90=errs[ceil(.90*len(errs))-1], max=errs[-1]))
    return scans

if __name__ == '__main__':
    data = json.loads(Path(__file__).with_name("window_stats.json").read_bytes())
    print(json.dumps(measure([e["events"] for e in data["episodes"]]), indent=2))
