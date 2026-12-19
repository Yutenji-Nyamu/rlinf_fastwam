"""Replay the GAR guided-stage sampler on CPU. No simulator or model update.

From the training environment run python cases118.py DEPLOYMENT RAW_WINDOWS_JSON.
Only the label indices plus actions from official episode zero are needed.
"""
from pathlib import Path
import argparse
import json
import sys
import numpy as np


def analyze(deploy, windows, steps=50000, seed=1000):
    sys.path[:0] = [str(deploy / name) for name in ("training", "rlinf")]
    from gar_worker117 import priority_table, probabilities, targets
    from size_pools import PoolWindows
    from label114 import labels, identify
    from curriculum116 import read
    from nested import CHANNELS
    from pyarrow import parquet as pq

    manifest = json.loads(windows.read_bytes())
    table = priority_table(manifest)
    episodes = read("label114.json")["events"]
    # Identify the actual time and role for each of the four priority ranks.
    roles = [r for group in labels(episodes[0]["spans"]) for _, r in group]
    kind = np.full((len(table), 4), -1, dtype=np.int8)
    where = np.zeros_like(kind)
    for row, episode in zip(manifest["raw"], episodes):
        starts = np.arange(row["spans"][0][1])
        for sl, group in zip(CHANNELS, labels(episode["spans"])):
            for action, role in group:
                rel = action - starts
                chosen = (rel >= 1) & (rel <= 50)
                keys, loc = row["offset"] + starts[chosen], rel[chosen]
                rank = table[keys, loc - 1, sl.start] - 1
                assert (rank < 4).all() and (kind[keys, rank] == -1).all()
                kind[keys, rank], where[keys, rank] = roles.index(role), loc
    available = (kind >= 0).sum(1)
    assert np.array_equal((kind >= 0), np.arange(4) < available[:, None])
    assert np.bincount(available).tolist() == [314, 3428, 3245, 4716, 1757]

    # Preserve original action values, in radians or aperture units, before normalization.
    src = Path(manifest["raw"][0]["root"]) / "data/chunk-000/episode_000000.parquet"
    ep = pq.read_table(src, columns=["observation.state", "action"], use_threads=False)
    commands = np.asarray([ep["observation.state"][0].as_py()] + ep["action"].to_pylist(), np.float32)
    assert json.loads(json.dumps(identify(commands))) == episodes[0]["spans"]
    values = {role: dict(action=t, command=commands[t, sl].tolist())
              for sl, group in zip(CHANNELS, labels(episodes[0]["spans"])) for t, role in group}
    cases = []
    for start in (1, 69, 81, 95, 101, 115, 119, 136, 153, 201, 251, 267):
        key = start - 1
        candidates = [dict(role=roles[r], slot=int(pos)) for r, pos in zip(kind[key], where[key]) if r >= 0]
        assert all(values[c["role"]]["action"] == key + c["slot"] for c in candidates)
        cases.append(dict(window=[start, min(start + 49, len(commands) - 1)], priority=candidates))

    # Worker uses a non-shuffled, rank-strided distributed sampler and one batch per update.
    windows = PoolWindows(manifest, {}, seed, 0, steps, 32)
    counts = np.zeros((len(table), 5), dtype=np.int64)
    p = probabilities()
    for step in range(steps):
        pairs = [windows.locate(step * 32 + i) for i in range(32)]
        ids = np.array([row["offset"] + frame for _, row, frame, _ in pairs])
        for rank in (0, 1):
            keys = ids[rank::2]
            rng = np.random.default_rng([117, seed, rank, step])
            budget = rng.choice(5, len(keys), p=p)
            mask = targets(table, keys, seed, rank, step)
            assert np.array_equal(mask[:, :, [0, 6, 7, 13]].sum((1, 2)),
                                  np.minimum(budget, available[keys]))
            if step in (0, 500, steps - 1):
                assert np.array_equal(mask, table[keys] <= budget[:, None, None])
            np.add.at(counts, (keys, budget), 1)

    by_request = np.zeros((5, 5), dtype=np.int64)
    for k in range(5):
        np.add.at(by_request[k], np.minimum(k, available), counts[:, k])
    assert by_request.sum() == steps * 32

    def summarize(hist):
        by_role = np.bincount(kind[:, 0].clip(min=0), weights=hist, minlength=len(roles)).astype(int)
        by_position = np.bincount(where[:, 0], weights=hist, minlength=51).astype(int)
        assert not by_position[0] and by_role.sum() == by_position.sum() == hist.sum()
        return dict(n=int(hist.sum()), first_role=dict(zip(roles, by_role.tolist())),
                    first_slot=by_position[1:].tolist(), ten_step_bins=by_position[1:].reshape(5, 10).sum(1).tolist())

    by_actual = {}
    for k in range(1, 5):
        hist = np.where(available == k, counts[:, k:].sum(1), counts[:, k]) * (available >= k)
        assert hist.sum() == by_request[:, k].sum()
        item = summarize(hist)
        item["all_slots"] = [np.bincount(where[:, j], weights=hist, minlength=51).astype(int)[1:].tolist()
                             for j in range(k)]
        item["roles_by_rank"] = [dict(zip(roles, np.bincount(kind[:, j].clip(min=0), weights=hist,
                                                             minlength=len(roles)).astype(int).tolist()))
                                 for j in range(k)]
        by_actual[str(k)] = item
    return dict(method="CPU replay of scheduled guided-stage draws, no model updates",
                seed=seed, steps=steps, global_batch=32, episodes=len(episodes), starts=len(table),
                requested_to_actual=by_request.tolist(), actual=by_request.sum(0).tolist(),
                request_one_valid=summarize(counts[:, 1] * (available > 0)),
                by_actual=by_actual, episode_zero=dict(controls=values, examples=cases))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("deployment", type=Path)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=1000)
    args = ap.parse_args()
    print(json.dumps(analyze(args.deployment, args.manifest, args.steps, args.seed)))
