"""Timing by the slow card's first active lane. Use on the original Linux volume."""
from pathlib import Path
from collections import Counter
import statistics as st
import time
import subprocess
import json


def birth(paths):
    rows = subprocess.check_output(["stat", "-c", "%w", *paths], text=True).splitlines()
    return [time.mktime(time.strptime(r[:19], "%Y-%m-%d %H:%M:%S")) + float(r[19:].split()[0]) for r in rows]


def analyze(path):
    timeline = []
    sizes = Counter()
    close_pairs = 0
    for log in sorted(path.glob("batches-g?.jsonl")):
        card = log.stem.split("-")[-1]
        batches = list(map(json.loads, log.read_bytes().splitlines()))
        for wi, f in enumerate(sorted(path.glob(f"wave-*-{card}.json"))):
            r = json.loads(f.read_bytes())
            start = int(f.name.split("-")[1])/1e9
            stop = start + r["seconds"]
            seeds = r["completed"]
            assert len(seeds) == 48 and r["lanes"] == 4 and not r["stalled"] and not r["code"]
            folders = [path / f"seed-{s}" for s in seeds]
            times = list(zip(birth(folders), [(p/"initial.json").stat().st_mtime for p in folders]))
            lanes = [times[i::4] for i in range(4)]
            bs = [b for b in batches if start <= b["time"] <= stop]
            sizes.update(len(x["requests"]) for x in bs)
            close_pairs += sum(0 <= b["time"]-b["seconds"]-a["time"] < .020 for a,b in zip(bs,bs[1:]))
            first = bs[0]["time"] - bs[0]["seconds"]
            requests = [x for b in bs for x in b["requests"]]
            assert {x["seed"] for x in requests} == set(seeds)
            # Anchor the decomposition on the lane supplying the first batch.
            lane = lanes[seeds.index(requests[0]["seed"]) % 4]
            gaps = [a-y for ln in lanes for (_, y), (a, _) in zip(ln, ln[1:])]
            assert min(gaps) >= -.005 and max(gaps) < 100
            chain = [lane[0][0]-start, lane[0][1]-lane[0][0],
                     sum(y-x for x, y in lane[1:]),
                     sum(a-y for (_, y), (a, _) in zip(lane, lane[1:])),
                     first-lane[-1][1]]
            assert abs(sum(chain) - (first-start)) < .01
            assert chain[-1] >= -.1
            timeline.append(dict(card=card, wave=wi, stop=stop, start=start, chain=chain, gaps=gaps,
                                 stagger=max(l[-1][1] for l in lanes)-min(l[-1][1] for l in lanes),
                                 policy=sum(b["seconds"] for b in bs), span=bs[-1]["time"]-first,
                                 batches=len(bs), calls=len(requests), peak=r["peak_mib"]))
    assert len(timeline) == 4
    critical = [max([t for t in timeline if t["wave"] == i], key=lambda x:x["stop"]) for i in (0, 1)]
    gaps = [d for t in timeline for d in t["gaps"]]
    return dict(build_s=[round(sum(p), 3) for p in zip(*(t["chain"] for t in critical))],
                infer_sum_s=round(sum(t["policy"] for t in critical), 3),
                run_span_s=round(sum(t["span"] for t in critical), 3),
                lane_spread_s=[round(t["stagger"], 2) for t in timeline],
                gaps_n=len(gaps), gap_median_s=round(st.median(gaps), 4),
                gap_p90_s=round(st.quantiles(gaps, n=10)[8], 4),
                batches=sum(t["batches"] for t in timeline), calls=sum(t["calls"] for t in timeline),
                batch_sizes=dict(sorted(sizes.items())), pairs_within_20ms=close_pairs,
                peak=max(t["peak"] for t in timeline))


def report(root):
    for spec in json.loads((root/"candidates.json").read_bytes()):
        if (root/(spec["label"] + ".json")).is_file():
            print(json.dumps(dict(step=spec["step"], budget=spec.get("budget"),
                                  **analyze(root/"rollouts"/spec["label"]/"formal/A"))))


if __name__ == "__main__":
    import sys
    report(Path(sys.argv[1]))
