"""CPU replay. Run in the training environment with DEPLOYMENT GUIDED_JOB EVAL_ROOT."""
import json
import os
import sys
from collections import Counter
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import yaml


def read(path):
    return json.loads(path.read_bytes())


def replay(base, job):
    src = base / "rlinf/docs/rpent_robotwin_pi05/visual_steering_20261202/gar"
    sys.path[:0] = [str(base / "training"), str(base / "rlinf"), str(src)]
    from size_pools import PoolWindows
    from gar_worker117 import priority_table, probabilities, targets
    from label114 import labels
    from nested import CHANNELS

    cfg = yaml.safe_load(max(job.glob("launches/*/resolved.yaml")).read_text())
    seed, batch, micro = (cfg["actor"][k] for k in ("seed", "global_batch_size", "micro_batch_size"))
    steps = cfg["runner"]["max_steps"]
    assert not cfg["runner"]["resume_dir"] and (seed, batch, micro, steps) == (1000, 32, 16, 50000)
    manifest = read(Path(cfg["data"]["size_manifest"]))
    windows = PoolWindows(manifest, {}, seed, 0, steps, batch)
    priority = priority_table(manifest)
    order = [[] for _ in priority]
    lengths = np.zeros(len(order), int)
    for row, item in zip(manifest["raw"], read(src / "label114.json")["events"]):
        n = row["spans"][0][1]
        for start in range(n):
            key = row["offset"] + start
            lengths[key] = min(n - start, 50)
            for sl, group in zip(CHANNELS, labels(item["spans"])):
                for t, role in group:
                    if 1 <= t - start <= lengths[key]:
                        rank = priority[key, t - start - 1, sl.start]
                        order[key].append((int(rank), role, t - start, sl.start, sl.stop - sl.start))
            order[key].sort()
            assert [v[0] for v in order[key]] == list(range(1, len(order[key]) + 1))
    available = np.array(list(map(len, order)))
    counts = np.zeros((len(order), 5), np.int64)
    hist = np.zeros((2, 5), np.int64)
    snapshots = {}
    p = probabilities()
    for step in range(steps):
        draws = (windows.locate(step * batch + i) for i in range(batch))
        ids = np.array([row["offset"] + frame for _, row, frame, _ in draws])
        for rank in (0, 1):
            keys = ids[rank::2]
            budget = np.random.default_rng([117, seed, rank, step]).choice(5, micro, p=p)
            mask = targets(priority, keys, seed, rank, step)
            k = mask[..., [0, 7, 6, 13]].sum((1, 2))
            assert np.array_equal(k, np.minimum(available[keys], budget))
            np.add.at(counts, (keys, budget), 1)
            hist[rank] += np.bincount(k, minlength=5)
        if step + 1 in (500, 44000, 50000):
            snapshots[str(step + 1)] = hist.sum(0).tolist()
            if step + 1 == 44000:
                counts44 = counts.copy()
    for rank in (0, 1):
        actual = read(job / f"gar-rank-{rank}.json")
        assert actual["step"] == steps and actual["batch"] == micro
        assert actual["guidance_since_launch"] == hist[rank].tolist()
        assert Path(actual["parent"]).name == "global_step_50000"
    cross = np.zeros((5, 5), np.int64)
    for req in range(5):
        np.add.at(cross[req], np.minimum(available, req), counts[:, req])
    assert np.array_equal(cross.sum(0), hist.sum(0))
    info = dict(seed=seed, batch=batch, micro=micro, steps=steps, receipts_by_rank=hist.tolist(),
                actual_by_step=snapshots, requested_to_actual=cross.tolist(),
                requested_p=p.tolist(), actual_pct=(100 * cross.sum(0) / counts.sum()).tolist(),
                both_stages_empty_pct=50 * (1 + cross[:, 0].sum() / counts.sum()))

    def collect(freq):
        result = Counter()
        for key, totals in enumerate(freq):
            for req, n in enumerate(totals):
                if n:
                    goals = tuple(v[1:] for v in order[key][:req])
                    result[(int(lengths[key]), goals)] += int(n)
        return result
    return info, collect(counts), collect(counts44)


def summarize(rows):
    counts, cells, slots, known = (np.zeros(5, np.int64) for _ in range(4))
    kinds, channels = Counter(), Counter()
    positions = np.zeros((5, 50), np.int64)
    by_role = {}
    short = np.zeros(5, np.int64)
    for (length, goals), n in rows.items():
        k = len(goals)
        counts[k] += n
        short[k] += (length < 50) * n
        cells[k] += 14 * length * n
        slots[k] += len(set(g[1] for g in goals)) * n
        offsets = set()
        for role, slot, offset, width in goals:
            by_role.setdefault(role, np.zeros(5, np.int64))[k] += n
            positions[k, slot - 1] += n
            known[k] += width * n
            offsets.add(offset)
        for idx in offsets:
            channels[str(idx)] += n
        kinds[("none", "arm", "jaw", "both")[int(bool(offsets & {0, 7})) +
                                             2 * int(bool(offsets & {6, 13}))]] += n
    guided = int(counts[1:].sum())
    return dict(n=int(counts.sum()), k=counts.tolist(), short_by_k=short.tolist(),
                k_pct=(counts * 100 / counts.sum()).round(5).tolist(),
                real_cells=cells.tolist(), known_cells=known.tolist(),
                known_per_window=(known / counts).round(4).tolist(),
                unknown_cells=(cells - known).tolist(), distinct_marked_times=slots.tolist(),
                known_pct=round(float(100 * known.sum() / cells.sum()), 5),
                guided_known_pct=round(float(100 * known.sum() / cells[1:].sum()), 5),
                guided_windows=guided, guided_known_per_window=round(float(known.sum() / guided), 4),
                guided_marked_time_pct=round(float(1400 * slots.sum() / cells[1:].sum()), 5),
                any_channel_by_offset=dict(channels), window_types=dict(kinds),
                role_counts_by_k={k: v.tolist() for k, v in sorted(by_role.items())},
                ten_step_bins_by_k=positions.reshape(5, 5, 10).sum(2).tolist())


def evaluation(root):
    selection = root / "guided-selection"
    for spec in read(selection / "candidates.json"):
        x = read(selection / (spec["label"] + ".json"))
        if (x["step"], x["budget"]) == (44000, 4):
            folder = selection / "rollouts" / spec["label"] / "formal/A"
            calls = Counter()
            for path in folder.glob("seed-*/chunks.jsonl"):
                for line in path.read_bytes().splitlines():
                    goals = json.loads(line)["gar"]["goals"]
                    calls[50, tuple((g["role"], g["slot"], g["offset"], len(g["values"]))
                                    for g in goals)] += 1
            assert summarize(calls)["k"] == x["actual_counts"]
            return calls
    raise ValueError("Missing 44k four-point result")


def match(train, calls):
    # A target at a particular relative time can occur in a different combination of goals.
    exact, roles, events = Counter(), Counter(), Counter()
    for (_, goals), n in train.items():
        exact[goals] += n
        roles[tuple(g[0] for g in goals)] += n
        for g in goals:
            events[g] += n
    return [dict(pattern=[f"{r}@{s}" for r, s, _, _ in goals], calls=n,
                 train44_same_roles=roles[tuple(g[0] for g in goals)], train44_same_roles_slots=exact[goals],
                 train44_individual_role_slot=[events[g] for g in goals])
            for (_, goals), n in calls.most_common() if goals]


def completion(root):
    off = read(root / "conditioned.json")
    assert off["step"] == 44000 and off["common_unknown"] == 686 and off["episodes"] == 50
    scores = {}
    for phase in ("pick", "align", "all"):
        rows = [row for row in off["examples"] if phase in (row["phase"], "all")]
        scores[phase] = {"n": len(rows)}
        for metric in ("active_arm_mae_deg", "active_jaw_mae"):
            vals = np.array([r[metric] for r in rows])
            assert np.allclose(vals.mean(0), off["means"][phase][metric])
            scores[phase][metric] = dict(mean=vals.mean(0).round(8).tolist(),
                                         lower_than_k0=(vals < vals[:, :1]).sum(0).tolist())
    return scores


def report(base, job, root):
    info, train, train44 = replay(base, job)
    calls = evaluation(root)
    losses = read(job / "checkpoint-loss-history.json")
    means = [losses[str(i)] for i in range(500, 50001, 500)]
    return dict(replay=info, train50=summarize(train), train44=summarize(train44),
                eval44_cap4=summarize(calls), matched44=match(train44, calls),
                loss_mean_per_500=means, lowest_step=500 * (1 + means.index(min(means))),
                mean_per_5000=np.array(means).reshape(10, 10).mean(1).tolist(),
                paired_completion44=completion(root))


if __name__ == "__main__":
    print(json.dumps(report(*map(Path, sys.argv[1:])), indent=2))
