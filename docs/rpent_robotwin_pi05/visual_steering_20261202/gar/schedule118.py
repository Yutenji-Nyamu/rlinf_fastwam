"""Compare the actual GAR labels at random and fixed starts. No training or execution."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from label114 import draw_mask, labels
from nested import CHANNELS


def audit(root, stride):
    cases = json.loads((root / "label114.json").read_bytes())["events"]
    episodes = json.loads((root / "index112.json").read_bytes())["episodes"]
    capacity = Counter()
    added = [Counter() for _ in range(4)]
    by_ep = []
    for case, meta in zip(cases, episodes):
        assert case["episode"] == meta["episode"]
        starts = np.arange(0, meta["starts"], stride)
        spans = case["spans"]
        previous = draw_mask(spans, starts, 0)
        per_ep = []
        for rank in range(4):
            mask = draw_mask(spans, starts, rank + 1)
            assert not (previous & ~mask).any()
            difference = mask & ~previous
            unique = difference[:, :, [0, 6, 7, 13]].sum((1, 2))
            assert unique.max() <= 1
            per_ep.append(int(unique.sum()))
            for sl, group in zip(CHANNELS, labels(spans)):
                for action, role in group:
                    loc = action - 1 - starts
                    win = np.where((0 <= loc) & (loc < 50))[0]
                    count = difference[win, loc[win], sl.start].sum()
                    if count:
                        added[rank][role] += int(count)
            previous = mask
        by_ep.append(per_ep)
        capacity.update(map(int, previous[:, :, [0, 6, 7, 13]].sum((1, 2))))
    total = sum(capacity.values())
    stages = []
    for rank, roles in enumerate(added, 1):
        count = sum(roles.values())
        assert count == sum(n for k, n in capacity.items() if k >= rank)
        stages.append(dict(budget=rank, changed_windows=count,
                           episodes=sum(x[rank-1] > 0 for x in by_ep), extra_roles=roles,
                           mean_given=sum(min(k, rank) * n for k, n in capacity.items()) / total))
    return dict(windows=total, available=dict(sorted(capacity.items())), additional=stages)


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    print(json.dumps(dict(all_starts=audit(base, 1), every_50=audit(base, 50)), indent=2))
