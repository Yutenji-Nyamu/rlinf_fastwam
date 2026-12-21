"""Read-only 400-action accounting from the original Linux evaluation and timestamps."""
from collections import Counter
import json
from pathlib import Path
import statistics as st
import sys


def read(path):
    return json.loads(path.read_bytes())


def rows(folder):
    cases = {}
    for f in folder.glob("seed-*/result.json"):
        result = read(f)
        seed, n = result["seed"], result["steps"]
        assert read(f.parent / "initial.json")["limit"] == 700
        chunks = list(map(json.loads, (f.parent / "chunks.jsonl").read_bytes().splitlines()))
        starts = [c["start"] for c in chunks]
        assert starts == [0] + [c["end"] for c in chunks[:-1]]
        assert len(chunks) == result["calls"] and chunks[-1]["end"] == n
        cases[seed] = (n, result["native_success"], starts)
    assert len(cases) == 192
    return cases


def counts(cases):
    data = list(cases.values())
    wins = [n for n, ok, _ in data if ok]
    return dict(episodes=len(data), wins700=len(wins), wins400=sum(n <= 400 for n in wins),
                latest_win=max(wins), actions700=sum(n for n, _, _ in data),
                actions400=sum(min(n, 400) for n, _, _ in data),
                calls700=sum(len(seq) for _, _, seq in data),
                calls400=sum(t < 400 for _, _, seq in data for t in seq),
                over400=sum(n > 400 for n, _, _ in data))


def mtime(f):
    return f.stat().st_mtime


def card_run(folder, receipt, requests, cases):
    w = read(receipt)
    ids = w["completed"]
    assert w["lanes"] == 4 and len(ids) == 48 and not w["code"] and not w["stalled"]
    t0 = int(receipt.stem.split("-")[1]) / 1e9
    done = t0 + w["seconds"]
    batches = [b for b in requests if t0 <= b["time"] <= done]
    by_call = {}
    tail_only, mixed, tail_seconds = 0, 0, 0.
    for b in batches:
        cut = 0
        for r in b["requests"]:
            seed, call = r["seed"], r["call"]
            assert seed in ids and (seed, call) not in by_call and r["numerical_width"] == 16
            by_call[seed, call] = b["time"] - b["seconds"]
            cut += call > 8
        if cut == len(b["requests"]):
            tail_only += 1
            tail_seconds += b["seconds"]
        elif cut:
            mixed += 1
    assert set(by_call) == {(seed, c + 1) for seed in ids for c in range(len(cases[seed][2]))}
    assert all(cases[seed][2] == list(range(0, cases[seed][0], 50)) for seed in ids)
    lanes = []
    for i in range(4):
        finishes = []
        for seed in ids[i::4]:
            case = folder / f"seed-{seed}"
            end = mtime(case / "result.json")
            if cases[seed][0] <= 400:
                finishes.append((end, end, end))
                continue
            # The 8th prediction is saved before executing actions 351..400.
            # The 9th batch starts only after the episode has executed action 400.
            before = mtime(case / "input-0350.npz")
            after = by_call[seed, 9]
            last = mtime(case / "chunks.jsonl")
            assert before <= after <= mtime(case / "input-0400.npz") <= last <= end
            # Keep the measured final render, scorer and result-writing interval intact.
            finishes.append((end, after + end - last, before + end - last))
        # 12 independent episode threads in this worker. Hold observed teardown constant.
        original, late, early = map(max, zip(*finishes))
        log_end = mtime(folder / f"{receipt.stem}-{i}.log")
        assert original <= log_end <= done
        lanes.append((log_end, log_end - original + late, log_end - original + early))
    old, late, early = map(max, zip(*lanes))
    return dict(finish=(done, done - old + late, done - old + early),
                batches=len(batches), tail_batches=tail_only, mixed=mixed,
                tail_batch_s=tail_seconds, lanes_with_time_gain=sum(a > b for a, b, c in lanes),
                clipped=sum(cases[s][0] > 400 for s in ids))


def timing(folder, cases):
    waves = []
    logs = {card: list(map(json.loads, (folder/f"batches-g{card}.jsonl").read_bytes().splitlines()))
            for card in (5, 6)}
    files = {card: sorted(folder.glob(f"wave-*-g{card}.json")) for card in logs}
    assert all(len(v) == 2 for v in files.values())
    assert sorted(s for fs in files.values() for f in fs for s in read(f)["completed"]) == sorted(cases)
    for w in (0, 1):
        cards = [card_run(folder, files[k][w], logs[k], cases) for k in logs]
        # Cards run concurrently. The next wave awaits both.
        old, late, early = map(max, zip(*(x["finish"] for x in cards)))
        out = {k: sum(c[k] for c in cards) for k in cards[0] if k != "finish"}
        out["tail_batch_s"] = round(out["tail_batch_s"], 3)
        out["late_cut_gain_s"] = round(old - late, 3)
        out["early_cut_gain_s"] = round(old - early, 3)
        waves.append(out)
    assert sum(x["batches"] for x in waves) == sum(map(len, logs.values()))
    return waves

def summarize(groups):
    out = {k: sum(r[k] for r in groups) for k in
           ("episodes", "wins700", "wins400", "over400", "actions700", "actions400", "calls700", "calls400")}
    if "waves" in groups[0]:
        waves = [w for g in groups for w in g["waves"]]
        out.update({k: round(sum(w[k] for w in waves), 3) for k in waves[0]})
        out["waves_with_gain"] = sum(w["late_cut_gain_s"] > 0 for w in waves)
    return out


def audit(root, evaluation, index):
    runs, soft = {}, {}
    for stage in ("guided-selection", "raw-selection"):
        s = root / stage
        groups = []
        for item in read(s / "candidates.json"):
            folder = s / "rollouts" / item["label"] / "formal/A"
            data = rows(folder)
            t = counts(data)
            assert t["wins700"] == read(s / (item["label"] + ".json"))["success"]
            groups.append(dict(step=item["step"], k=item.get("budget"), **t, waves=timing(folder, data)))
        assert len(groups) == (15 if stage.startswith("guided") else 3)
        runs[stage] = dict(groups=groups, total=summarize(groups))
    for name, step in [("early", 27000), ("best", 29000), ("final", 30000)]:
        label = f"cabinet-joint113-reopen113-{name}-22500-{step}-cabinet-train-origin192-v1"
        data = rows(evaluation / label / "formal/A")
        soft[step] = dict(**counts(data), seed892_steps=data[892][0], seed892_call_starts=data[892][2])
    demos = [r["starts"] for r in read(index)["episodes"]]
    return dict(**runs, recovery=soft, demonstration=dict(n=len(demos), total=sum(demos),
                mean=st.mean(demos), median=st.median(demos), min=min(demos), max=max(demos),
                histogram=dict(sorted(Counter(demos).items()))))


if __name__ == "__main__":
    print(json.dumps(audit(*map(Path, sys.argv[1:])), indent=1))
