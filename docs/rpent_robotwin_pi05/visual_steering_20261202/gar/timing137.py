"""Reconstruct scene setup and memory-read timing on the original guided-selection volume."""
import json
import statistics as st
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import timing134
import timing135


def clock(t):
    return datetime.fromtimestamp(t, timezone(timedelta(hours=8))).strftime("%H:%M:%S.%f")[:-3]


def mean(seq):
    return round(st.mean(seq), 4)


def collect(root, driver_log=None):
    read = timing134.read
    specs = read(root / "candidates.json")
    assert [(r["step"], r["budget"]) for r in specs] == [
        (step, k) for step in (50000, 44000, 45000) for k in range(5)]
    summaries, rows, scenes = [], [], []
    for i, spec in enumerate(specs):
        path = root / "rollouts" / spec["label"] / "formal/A"
        broad = timing134.measure(root, spec)
        fine = timing135.analyze(path)
        summary = {k: broad[k] for k in ("wall", "load", "calls")}
        summary["before"] = sum(w["before"] for w in broad["waves"])
        summary["run"] = sum(w["run"] for w in broad["waves"])
        summary["close"] = broad["other"] + sum(w["drain"] for w in broad["waves"])
        summary["policy"] = fine["infer_sum_s"]
        summary.update(zip(("process", "first", "later", "gaps", "pre_policy"), fine["build_s"]))
        summaries.append(summary)
        assignments, workers = {}, []
        for wave, pair in enumerate(zip(*(sorted(path.glob(f"wave-*-g{card}.json"))
                                          for card in (5, 6))), 1):
            first_at = min(int(f.stem.split("-")[1])/1e9 for f in pair)
            per_card = []
            for f in pair:
                w = read(f)
                card = w["card"]
                folders = [path / f"seed-{s}" for s in w["completed"]]
                starts = timing135.birth(folders)
                ends = [(p / "initial.json").stat().st_mtime for p in folders]
                durations = [b-a for a, b in zip(starts, ends)]
                assert len(durations) == 48 and min(durations) > 0
                for j, seed in enumerate(w["completed"]):
                    assignments[wave, card, j] = seed
                for lane in range(4):
                    lines = (path / f"{f.stem}-{lane}.log").read_text(errors="replace").splitlines()
                    [log] = [json.loads(x.split("gar_memory135 ")[-1])
                             for x in lines if "gar_memory135 {" in x]
                    assert (log["card"], log["field"], log["reads"]) == (card, "free", 11)
                    workers.append(log)
                per_card.append(dict(card=card, peak_mib=w["peak_mib"],
                                     medians=[round(st.median(durations[j:j+4]), 2)
                                              for j in range(0, 48, 4)]))
                scenes.extend((i, wave, card, j, a, d) for j, (a, d) in enumerate(zip(starts, durations)))
            rows.append(dict(step=spec["step"], budget=spec["budget"], wave=wave,
                             start=clock(first_at), cards=per_card))
        if i == 0:
            reference = assignments
            assert len(set(reference.values())) == 192
        assert reference == assignments and len(workers) == 16
        summary.update(memory_worker_sum=sum(r["seconds"] for r in workers),
                       cli=sum(r["cli"] for r in workers), reads=sum(r["reads"] for r in workers))

    groups = [{k: mean(d[k] for d in seq) for k in summaries[0]}
              for seq in (summaries[:5], summaries[5:])]
    delta = {k: round(groups[1][k]-groups[0][k], 4) for k in groups[0]}
    share = {k: round(100*delta[k]/delta["wall"], 3)
             for k in ("before", "first", "later", "load", "run", "close")}
    # Equal seed, wave, card, lane, ordinal and guidance budget. 44k and 45k each
    # have one 50k reference per seed and budget.
    lookup = {(i,w,c,j): d for i,w,c,j,_,d in scenes}
    ratios = [d/lookup[i%5,w,c,j] for i,w,c,j,_,d in scenes if i >= 5]
    # Pair four-lane medians across cards after removing each position's average.
    def synchrony(waves):
        pairs = []
        for w in (1, 2):
            for j in range(1, 12):
                values = [[card["medians"][j] for card in r["cards"]]
                          for r in waves if r["wave"] == w]
                means = list(map(st.mean, zip(*values)))
                pairs.extend((a-means[0], b-means[1]) for a,b in values)
        return round(sum(a*b for a,b in pairs) /
                     (sum(a*a for a,b in pairs)*sum(b*b for a,b in pairs))**.5, 4)
    transition = []
    for slot in range(8, 13):
        values = [(a,d) for i,w,c,j,a,d in scenes if i==4 and w==2 and j//4+1==slot]
        transition.append(dict(slot=slot, start_median=clock(st.median(a for a,d in values)),
                               median=round(st.median(d for a,d in values), 3),
                               min=round(min(d for a,d in values), 3), max=round(max(d for a,d in values), 3)))
    probe = root.parent / "probe135/real/exit.json"
    gate = dict(result=read(probe)["skipped"], at=clock(probe.stat().st_mtime),
                to_manifest=round((root/"candidates.json").stat().st_mtime-probe.stat().st_mtime, 4))
    if driver_log:
        gate["after_last_driver_write"] = round(probe.stat().st_mtime-driver_log.stat().st_mtime, 4)
    return dict(unit="seconds, memory MiB, time UTC+8. Each median is over four lanes per card and slot.",
                preflight=gate,
                scenes=len(scenes), workers=len(scenes)//12, reads=sum(r["reads"] for r in summaries),
                cli=sum(r["cli"] for r in summaries), first5=groups[0], last10=groups[1],
                delta=delta, fraction_of_wall_delta_pct=share,
                matched=dict(n=len(ratios), slower=sum(x>1 for x in ratios), median_ratio=round(st.median(ratios),4)),
                cross_card_slot_residual_r=[synchrony(rows[:10]),synchrony(rows[10:])],
                group5_wave2=transition, waves=rows)


if __name__ == "__main__":
    print(json.dumps(collect(*map(Path, sys.argv[1:])), ensure_ascii=False))
