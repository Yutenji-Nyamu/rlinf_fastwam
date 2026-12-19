"""Replay the GAR B32 sampler on CPU. Each clean frame has one fixed tokenization."""
import argparse
import json
from pathlib import Path

from size_pools import PoolWindows, read


def forecast(pools, seed, start, stop=50000):
    windows = PoolWindows(pools, {}, seed, start, stop, global_batch=32)
    rows = pools["raw"]
    assert list(pools) == ["raw"] and len({row["root"] for row in rows}) == 1
    total = sum(b - a for row in rows for a, b in row["spans"])
    banks = [set(), set()]
    first_hit = None
    blocks = []
    left = start
    while left < stop:
        right = min(stop, (left // 5000 + 1) * 5000)
        warm = 0
        for step in range(left + 1, right + 1):
            # PoolWindows adds start * 32. DistributedSampler(shuffle=False)
            # gives rank 0 the even indices and rank 1 the odd ones, 16 each.
            offset = (step - start - 1) * 32
            hit = True
            for rank, bank in enumerate(banks):
                if len(bank) == total:
                    continue
                before = len(bank)
                for ix in range(offset + rank, offset + 32, 2):
                    _, row, frame, _ = windows.locate(ix)
                    bank.add(row["offset"] + frame)
                hit &= len(bank) == before
            if hit:
                warm += 1
                if first_hit is None:
                    first_hit = step
        blocks.append(dict(first_step=left + 1, last_step=right, warm_batches=warm,
                           cold_batches=right - left - warm, entries_by_rank=list(map(len, banks))))
        left = right
    hits = sum(block["warm_batches"] for block in blocks)
    return dict(resume_step=start, final_step=stop, entries_by_rank=list(map(len, banks)),
                first_hit_step=first_hit, warm_batches=hits, cold_batches=stop - start - hits,
                blocks=blocks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("windows", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    pools = read(args.windows)
    print(json.dumps(dict(seed=args.seed, raw=forecast(pools, args.seed, 9500),
                          guided=forecast(pools, args.seed, 0)), indent=2))
