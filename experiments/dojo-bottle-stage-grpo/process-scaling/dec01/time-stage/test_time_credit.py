"""Exercise the real RLinf advantage route on exact action times and grouped historical trajectories."""
import gzip
import json
import math
from pathlib import Path
import statistics
import sys

import torch


def expected(group, rewards, mask, horizon, chunk, group_id):
    """Independent scalar reference using first-hit receipts, independent of the tensor implementation."""
    offset = group_id * len(group)
    stages = [[] for _ in range(4)]
    for lane, (length, one, two, three, success, _) in enumerate(group):
        stops = [one, two, three, length if success else -1]
        mask[:math.ceil(length / chunk), offset + lane] = True
        for k, (stop, increment) in enumerate(zip(stops, (.10, .15, .15, .60))):
            if stop > 0:
                steps, slot = divmod(stop - 1, chunk)
                rewards[steps, offset + lane, slot] += increment
            start = 0 if k == 0 else stops[k - 1]
            if start < 0:
                continue
            left = math.ceil(start / chunk)
            right = math.ceil((stop if stop > 0 else length) / chunk)
            if left < right:
                stages[k].append((offset + lane, left, right, stop))
    return stages


def check(groups, route):
    horizon, chunk, group_size = 700, 50, 8
    shape = (horizon // chunk, len(groups) * group_size)
    rewards = torch.zeros(*shape, chunk)
    mask = torch.zeros(*shape, 1, dtype=torch.bool)
    old = torch.zeros(shape)
    new = torch.zeros(shape)
    timing_groups = [0] * 4
    all_pass_groups = [0] * 4
    for row, group in enumerate(groups):
        for k, members in enumerate(expected(group, rewards, mask, horizon, chunk, row)):
            hits = [stop for _, _, _, stop in members if stop > 0]
            if not hits:
                continue
            binary = [int(stop > 0) for _, _, _, stop in members]
            mixed = len(hits) < len(binary)
            if len(set(hits)) > 1:
                timing_groups[k] += 1
                all_pass_groups[k] += int(not mixed)
            for i, left, right, stop in members:
                base = ((int(stop > 0) - statistics.mean(binary)) /
                        (statistics.stdev(binary) + 1e-6)) if mixed else 0.0
                delta = 0.0
                if stop > 0:
                    scale = min(1.0, base) if mixed else 1.0
                    delta = scale * (statistics.mean(hits) - stop) / horizon
                    assert not mixed or base + delta > 0
                old[left:right, i] = base
                new[left:right, i] = base + delta
    kwargs = dict(task_type="embodied", adv_type="grpo", rewards=rewards, loss_mask=mask, group_size=group_size)
    for mode, want in (("bottle_stages", old), ("bottle_stage_time", new)):
        got = route(advantage_mode=mode, **kwargs)["advantages"]
        torch.testing.assert_close(got[..., 0], want, rtol=1e-5, atol=1e-5)
        assert torch.isfinite(got).all() and not got[~mask].any()
    return {"episodes": len(groups) * group_size, "timing_groups": timing_groups,
            "previously_all_pass_groups_with_timing": all_pass_groups,
            "chunks_with_changed_credit": int(((new-old).abs() > 1e-6).sum())}


if __name__ == "__main__":
    sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
    from rlinf.algorithms.registry import calculate_adv_and_returns
    torch.set_num_threads(1)
    # The first two milestones can occur in one 50-step chunk. An earlier
    # successful finish must never confer credit on padded chunks or failures.
    group = [[350, 13, 22, 230, True, 100], [700, 13, 60, 180, False, 40],
             [420, 14, 80, 200, True, 100], [700, 14, 65, -1, False, 25],
             [700, 23, 70, 500, False, 40], [700, 25, 70, 240, True, 100],
             [700, 30, 70, -1, False, 25], [700, 30, 80, 400, False, 40]]
    # A second layout with all failures and tied first-stage times must be isolated.
    cold = [[700, 13, -1, -1, False, 10] for _ in range(8)]
    report = {"synthetic": check([group, cold], calculate_adv_and_returns)}
    if len(sys.argv) > 2:
        fixture = json.loads(gzip.decompress(Path(sys.argv[2]).read_bytes()))
        report["history"] = check(fixture, calculate_adv_and_returns)
    print(json.dumps(report))
