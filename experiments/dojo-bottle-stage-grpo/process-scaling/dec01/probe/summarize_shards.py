"""Reconstruct whole-round span, both-card overlap and within-card variation by width."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


def occupancy(waves):
    edges = sorted((when, delta) for pair in waves for start, end, _ in pair
                   for when, delta in ((start, 1), (end, -1)))
    seconds = [0.0] * 3
    active = 0
    previous = edges[0][0]
    for when, delta in edges:
        seconds[active] += when - previous
        active += delta
        previous = when
    assert active == 0
    return seconds


def combine(rows, child):
    summary = defaultdict(list)
    ranks = defaultdict(list)
    for row in rows:
        waves = row["waves"]
        step_s = row["tb"].get("time/step")
        if row["round"] <= 2 or row["round"] % 10 == 0 or not step_s or len(waves) not in (2, 4):
            continue
        width = 128 // len(waves)
        idle, one, both = occupancy(waves)
        sample = idle + one + both
        item = dict(step=row["round"], wall_s=step_s, span_s=sample, neither_collecting_s=idle,
                    one_collecting_s=one, both_collecting_s=both,
                    final_card_gap_s=abs(waves[-1][0][1] - waves[-1][1][1]),
                    load_balance_ceiling_s=one / 2,
                    concurrent_fraction=both / sample)
        matched = []
        for pair in waves:
            cards = [child.get((gpu, round(card[1], 2))) for gpu, card in zip((5, 6), pair)]
            if any(c is None or c["width"] != width for c in cards):
                break
            matched.append(cards)
        if len(matched) == len(waves):
            # A full wave contains chunk barriers. Whole-wave child totals can hide
            # a change in which child is slowest at the next barrier.
            slow_side = [cards[int(pair[1][1] > pair[0][1])] for pair, cards in zip(waves, matched)]
            action_gaps, reset_gaps = [], []
            for card in slow_side:
                work = [a + o for a, o, _ in card["shards"]]
                resets = [r for _, _, r in card["shards"]]
                action_gaps.append(max(work) - mean(work))
                reset_gaps.append(max(resets) - mean(resets))
            item.update(late_card_shard_cumulative_work_gap_s=sum(action_gaps),
                        late_card_shard_reset_gap_s=sum(reset_gaps))
            for cards in matched:
                for gpu, card in zip((5,6),cards):
                    work = [a + o for a, o, _ in card["shards"]]
                    ranks[width,gpu].append(work)
        summary[width].append(item)
    return {width: {"rounds": len(items), "steps": [v["step"] for v in items],
                    "means": {key: round(mean(v[key] for v in items if key in v), 4)
                              for key in sorted(set.union(*(set(v) for v in items)) - {"step"})},
                    "slowest_child_by_gpu": {
                        gpu: {"waves":len(samples),
                              "slowest_counts":[sum(v[i]==max(v) for v in samples) for i in range(4)],
                              "mean_work_s":[round(mean(v[i] for v in samples),2) for i in range(4)]}
                        for (w,gpu),samples in ranks.items() if w==width},
                    "shard_matched_rounds": sum("late_card_shard_cumulative_work_gap_s" in v for v in items)}
            for width, items in summary.items()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("rounds", type=Path)
    cli.add_argument("--shards", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    children = json.loads(args.shards.read_bytes()) if args.shards else {}
    index = {(int(gpu), w["end"]): w for gpu, values in children.items() for w in values}
    data = combine(json.loads(args.rounds.read_bytes())["rounds"], index)
    result = json.dumps(data, indent=2)
    if args.out:
        args.out.write_text(result+"\n", encoding="utf-8")
    print(result)
