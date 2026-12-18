"""Mixed per-channel budgets on the same 34 offline teacher demonstrations."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from nested import CHANNELS, interpolate
from semantic113 import proposal_order

def mix(actions, budgets):
    """Offline teacher replay. Four counts in left arm, right arm, left jaw, right jaw order."""
    dense = np.asarray(actions, float)
    out = dense.copy()
    for t in range(1, len(dense), 50):
        x = dense[t-1:t+50]
        order = proposal_order(x, 'edge', max(budgets))
        for j, sl in enumerate(CHANNELS):
            keep = np.zeros((1, len(x)), bool)
            keep[0, 0] = True
            keep[0, order[j][:budgets[j]]] = True
            out[t:t+50, sl] = interpolate(x[None, :, sl], keep)[0, 1:]
    return out


def audit(stage, demos, robot):
    """At the teacher jaw halfway point, measure planned TCP distance and predicted time drift."""
    from drawer_tools import functions
    fk, _ = functions(robot)
    labels = {}
    for idx in range(50):
        row = json.loads((stage / f'review-v2/episode_{idx:06d}.json').read_bytes())
        labels[int(row['seed'])] = row
    rows = []
    for seed, a in demos:
        label = labels[seed]
        a = np.asarray(a, float)
        for k in (1, 2):
            pred = mix(a, (k,) * 4)
            for name, event, side in [('grip_object', label['segments'][0]['stop'], 0),
                                      ('grip_handle', label['handle'], 1),
                                      ('release', label['release'], 0)]:
                sl, col = CHANNELS[side], 6 + 7 * side
                hand = ('left', 'right')[side]
                def pos(seq):
                    return np.asarray(fk(hand, seq[event - 1, sl])[:3])
                mm = 1000 * np.linalg.norm(pos(a) - pos(pred))
                edge = np.diff((pred[:, col] > .5).astype(int))
                change = np.flatnonzero(edge == (1 if name == 'release' else -1)) + 2
                lag = int(change[np.argmin(abs(change - event))] - event) if len(change) else None
                rows.append([seed, k, name, round(float(mm), 4), lag])
    return rows


def run(stage, budgets, part, nparts, inspect=False):
    from demo_playback import replay
    path = stage.parents[1] / 'ops/cabinet_cpu_replay.py'
    api = dict(__name__='__main__', __file__=str(path))
    exec(compile(path.read_text().split('if __name__=="__main__":')[0], str(path), 'exec'), api)
    api['enable']()
    if inspect:
        ep = api['restore'](0)
        print(json.dumps(audit(stage, json.load(sys.stdin), ep.task.robot)))
        return
    for seed, a in json.load(sys.stdin)[part::nparts]:
        row = replay(api, seed, mix(a, budgets))
        print(json.dumps(dict(row, mode='edge', n=budgets)), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', type=Path)
    p.add_argument('budgets', nargs=4, type=int, choices=range(1, 51),
                   help='left arm, right arm, left jaw, right jaw')
    p.add_argument('--part', type=int, default=0)
    p.add_argument('--nparts', type=int, default=1)
    p.add_argument('--audit', action='store_true', help='inspect all 1/2-point command pairs')
    args = p.parse_args()
    run(args.stage, args.budgets, args.part, args.nparts, args.audit)
