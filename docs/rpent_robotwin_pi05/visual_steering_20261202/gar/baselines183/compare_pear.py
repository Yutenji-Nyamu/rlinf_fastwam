"""Compare archived one-shot PEAR with its different-layout example and a fixed-order tool run.
Usage: python compare_pear.py DEMO_340 FIXED_0 MODEL_0
"""
import json
import sys
from pathlib import Path
import numpy as np


def read(folder, seed):
    status = json.loads((folder / 'result.json').read_text())
    assert status['seed'] == seed and status['stable'] and status['success']
    return [json.loads(s) for s in (folder / 'events.jsonl').read_text().splitlines()]


def compare(demo, fixed, actual):
    traces = [read(p, s) for p, s in zip((demo, fixed, actual), (340, 0, 0))]
    assert all(len(t) == 11 for t in traces)
    records = []
    for d, f, a in zip(*traces):
        name = d['item']
        assert name == f['item'] and len(a['commands']) == 1
        out = a['commands'][0]
        active = [k for k, v in out.items() if any(v.values())]
        assert len(active) == 1
        k = active[0]
        assert any(d['cmd'][k].values()) and any(f['cmd'][k].values())
        fields = ['x', 'y', 'z', 'roll', 'pitch', 'yaw'] if k.endswith('_arm') else ['width']
        def vec(cmd):
            return [cmd[k][u] for u in fields]
        row = dict(demo_item=name, effector=k, demo=vec(d['cmd']), fixed=vec(f['cmd']),
                   generated=vec(out), fixed_end=f['step'], model_end=a['step'])
        if isinstance(name, str):
            opts = json.loads(a['request'].strip().splitlines()[-1])
            assert len(opts) == 8 and len(fields) == 6
            row['now'] = opts[name]
            row['exact'] = row['now'] == row['generated']
            row['position_error_mm'] = round(float(10 * np.linalg.norm(
                np.subtract(row['now'][:3], row['generated'][:3]))), 4)
            row['rotation_max_rad'] = round(float(np.max(np.abs(
                np.subtract(row['now'][3:], row['generated'][3:])))), 5)
        else:
            assert len(fields) == 1 and row['demo'] == row['generated'] == row['fixed']
        records.append(row)
    with np.load(fixed / 'control.npz') as a, np.load(actual / 'control.npz') as b:
        x, y = a['actions'], b['actions']
        assert (len(x), len(y)) == (records[-1]['fixed_end'], records[-1]['model_end'])
        n = min(len(x), len(y))
        changed = np.flatnonzero(np.any(x[:n] != y[:n], axis=1))
        prefix = int(changed[0]) if len(changed) else n
    moves = [v for v in records if 'now' in v]
    return dict(demo_seed=340, test_seed=0, units='cm, radians; gripper width delta cm',
                comparison='now is the target named by the example evaluated on the actual current state',
                moves=len(moves), exact_moves=sum(v['exact'] for v in moves),
                max_position_error_mm=max(v['position_error_mm'] for v in moves),
                exact_gripper_calls=len(records)-len(moves),
                identical_initial_actions=prefix, records=records)


if __name__ == '__main__':
    print(json.dumps(compare(*map(Path, sys.argv[1:])), indent=2))
