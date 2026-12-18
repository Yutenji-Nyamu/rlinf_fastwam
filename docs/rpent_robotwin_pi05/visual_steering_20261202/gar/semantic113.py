"""Semantic anchors for one 14-D *proposal*. Truth is used only by the audit and replay entry points."""
import json
import sys
from pathlib import Path
import numpy as np
from nested import CHANNELS, ranks, interpolate


def phase_marks(values):
    """Given the *current proposal*, return jaw transition edges.
    Index 0 is current state, indices 1..H are planned commands.
    """
    changes = np.flatnonzero(np.abs(np.diff(values)) > 1e-05)
    groups = np.split(changes, np.flatnonzero(np.diff(changes) > 1) + 1)
    return [(int(g[0]), int(g[-1] + 1)) for g in groups if len(g)]


def prioritize(order, marks):
    return list(dict.fromkeys([i for i in marks if i > 0] + [int(i) for i in order]))


def proposal_order(x, mode='edge', depth=None):
    """Separate budgets for left arm, right arm, left jaw, right jaw."""
    depth = min(len(x) - 1, depth if depth is not None else len(x) - 1)
    old = [ranks(x[None, :, sl], depth)[0].tolist() for sl in CHANNELS]
    if mode == 'old':
        return old
    for side, jaw in enumerate((6, 13)):
        if mode == 'right' and side == 0:
            continue
        marks = phase_marks(x[:, jaw])
        if not marks:
            continue
        priority = [t for start, end in marks for t in (end, start)]
        if mode in ('edge', 'edgearm', 'handle'):
            priority = []
            for start, end in marks:
                d = np.abs(np.diff(x[start:end + 1, jaw]))
                last = end - int(len(d) > 1 and d[-1] < 0.5 * d.max())
                priority.extend([last, start, end])
        old[2 + side] = prioritize(old[2 + side], priority)[:depth]
        if mode == 'edgearm' or (mode == 'handle' and side == 1):
            old[side] = prioritize(old[side], [marks[0][0], len(x) - 1])[:depth]
    return old


def compress_semantic(actions, k=2, mode='edge'):
    dense = np.asarray(actions, float)
    out = dense.copy()
    for t in range(1, len(dense), 50):
        x = dense[t - 1:t + 50]
        order = proposal_order(x, mode, k)
        for j, sl in enumerate(CHANNELS):
            keep = np.zeros((1, len(x)), bool)
            keep[0, 0] = True
            keep[0, order[j][:k]] = True
            out[t:t + 50, sl] = interpolate(x[None, :, sl], keep)[0, 1:]
    return out


def thin_events(current, proposal, budgets, mode='edge'):
    """Four independently nested channel budgets. No later feedback or demonstration at runtime."""
    x = np.vstack([current, proposal])
    mask = np.zeros_like(proposal, dtype=bool)
    if len(budgets) != 4 or min(budgets) < 0 or max(budgets) > len(proposal):
        raise ValueError('one budget in 0..H for each arm and jaw')
    for sl, n, idx in zip(CHANNELS, budgets, proposal_order(x, mode, max(budgets))):
        mask[np.asarray(idx[:n], dtype=int) - 1, sl] = True
    return (np.where(mask, proposal, 0), mask)


def read_demos(stage):
    from prepare_cabinet import RAW, SOURCE, load_native
    import pyarrow.parquet as pq
    for i in range(50):
        label = json.loads((stage / f'review-v2/episode_{i:06d}.json').read_bytes())
        cols = pq.read_table(RAW / f'data/chunk-000/episode_{i:06d}.parquet', columns=['observation.state', 'action'], use_threads=False)
        s, a = [np.stack(c.to_pylist()) for c in cols.columns]
        native = load_native(SOURCE, i, s, a)
        xyz = [np.asarray(native['arms'][k]['tcp'])[native['indices'], :3] for k in ('left', 'right')]
        yield (a.astype(float), xyz, label)


def evaluate(demos):
    methods = ['old', 'right', 'jaws', 'edge', 'handle', 'edgearm']
    result = {method: {} for method in methods}
    for raw, xyz, lab in demos:
        a = np.asarray(raw, float)
        events = [('object_grip', 6, 0, lab['segments'][0]['stop']), ('handle_grip', 13, 1, lab['handle']), ('drawer_open', None, 1, lab['segments'][1]['stop']), ('lift', None, 0, lab['lift']), ('release', 6, 0, lab['release'])]
        for mode in methods:
            pred = compress_semantic(a, 2, mode)
            for name, jaw, side, event in events:
                if not event:
                    continue
                start = 1 + 50 * ((event - 2) // 50)
                x = a[start - 1:start + 50]
                chosen = start + np.asarray(proposal_order(x, mode, 2)[side])
                tcp = np.asarray(xyz[side])
                valid = chosen[chosen < len(tcp)]
                gap = float(1000 * np.linalg.norm(tcp[valid] - tcp[event], axis=1).min()) if len(valid) else float('inf')
                values = dict(arm_time_2=int(np.min(abs(chosen - event)) <= 2), arm_near_5mm=int(gap < 5))
                if jaw is not None:
                    change = np.flatnonzero((pred[:-1, jaw] > 0.5) != (pred[1:, jaw] > 0.5)) + 2
                    error = int(np.min(abs(change - event))) if len(change) else 100
                    values.update(grip_exact=int(error == 0), grip_2=int(error <= 2), grip_sum_steps=error)
                stats = result[mode].setdefault(name, dict(n=0))
                stats['n'] += 1
                for k, v in values.items():
                    stats[k] = stats.get(k, 0) + v
    return result



def sliding(demos):
    """All possible teacher windows including partial tails. Action 0 equals known initial rest."""
    result = dict(windows=0, changing=0)
    for raw, _, _ in demos:
        a = np.asarray(raw, float)
        ref = np.concatenate([a[:1], a])
        for start in range(len(a)):
            x = ref[start:start+51]
            result['windows'] += 1
            if not np.any(np.abs(np.diff(x[:, [6, 13]], axis=0)) > 1e-5):
                continue
            result['changing'] += 1
            for mode in ('old', 'edge'):
                order = proposal_order(x, mode, 3)
                for k in (1, 2, 3):
                    bad = []
                    for j in (2, 3):
                        sl = CHANNELS[j]
                        keep = np.zeros((1, len(x)), bool)
                        keep[0, 0] = True
                        keep[0, order[j][:k]] = True
                        pred = interpolate(x[None, :, sl], keep)[0, 1:]
                        bad.append(np.any((pred > .5) != (x[1:, sl] > .5)))
                    stats = result.setdefault(f'{mode}_{k}', dict(left=0, right=0, either=0))
                    for name, value in zip(stats, [*bad, any(bad)]):
                        stats[name] += int(value)
    return result


def run(stage, mode, k, part, nparts):
    from demo_playback import replay
    path = stage.parents[1] / 'ops/cabinet_cpu_replay.py'
    api = dict(__name__='__main__', __file__=str(path))
    exec(compile(path.read_text().split('if __name__=="__main__":')[0], str(path), 'exec'), api)
    api['enable']()
    for seed, a in json.load(sys.stdin)[part::nparts]:
        row = replay(api, seed, compress_semantic(a, k, mode))
        print(json.dumps(dict(row, mode=mode, n=k)), flush=True)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', type=Path)
    p.add_argument('mode', choices=['score', 'sliding', 'old', 'jaws', 'right', 'edge', 'handle', 'edgearm'])
    p.add_argument('--part', type=int, default=0)
    p.add_argument('--nparts', type=int, default=1)
    p.add_argument('-k', type=int, default=2)
    args = p.parse_args()
    if args.mode == 'sliding':
        print(json.dumps(sliding(read_demos(args.stage))))
    elif args.mode == 'score':
        print(json.dumps(evaluate(read_demos(args.stage))))
    else:
        run(args.stage, args.mode, args.k, args.part, args.nparts)
