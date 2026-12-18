"""Replay archived contacts and issued actions through Drawer112, stopping at the first divergence.

Usage: python cabinet_inherit113.py cases112-preview.json
No policy, scene creation or queue access. Preview outcomes come from CPU checks of these same actions.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from cabinet_train113 import REF, q, read
from cabinet_route112 import Drawer112


def replay(folder, first, right):
    seed = first['seed']
    case = folder / f'seed-{seed}'
    xyz0 = np.array(read(case / 'initial.json')['xyz'])
    log = read(case / 'slot-events.json')
    with np.load(case / 'scorer.npz') as data:
        track = data['step_xyz_tcp_grip_qpos']
    assert len(track) == len(log['contacts'])
    old = {v['start']: v['alert'] for v in log['checks']}
    task = SimpleNamespace(object=SimpleNamespace(get_pose=lambda: SimpleNamespace(p=xyz0[0])),
                           cabinet=SimpleNamespace(get_functional_point=lambda _: xyz0[1]))
    def preview(_, tape):
        if len(tape) == 50:
            assert first['old'] == old[0]
            return dict(entry=xyz0, cut=first['cut'], risk=first['risk'])
        # Only the first chunk uses the new sweep rule. For start=50 the original fall rule applies.
        assert len(tape) == 100
        hit = old[50]
        return dict(entry=track[49, 1:7].reshape(2, 3), cut=hit[1] if hit else None, risk='fall' if hit else None)

    with patch('cabinet_regrasp_slots.touched', return_value=lambda: np.diag(log['contacts'][k])):
        router = Drawer112(task, seed, 'joint', predict=preview)
    router.retried = not right
    def lookup(kind, s, tape, xyz):
        assert kind == 'carry' and s == seed
        return dict(alert=old[len(tape) - 50])

    state = dict(left_gripper=1.)
    xyz = xyz0
    with patch('cabinet_cache76.lookup', lookup):
        for chunk in map(json.loads, (case / 'chunks.jsonl').read_bytes().splitlines()):
            start, stop = chunk['start'], chunk['end']
            with np.load(case / f'input-{start:04d}.npz') as data:
                actions = data['actions']
            discarded = case / f'veto-{start:04d}.npy'
            rerun = router.plan(start, xyz, state, np.load(discarded) if discarded.exists() else actions)
            assert rerun == discarded.exists() and router.keys() == chunk['route'], (seed, start, router.keys(), chunk)
            for k in range(start, stop):
                row = track[k]
                xyz = row[1:7].reshape(2, 3)
                state = dict(left_tcp_pose=row[7:10], right_tcp_pose=row[10:13],
                             left_gripper=row[13], right_gripper=row[14])
                changed = router.after(k+1, xyz, state, actions[k-start], actions[k-start+1:])
                if router.brake is not None or router.right is not None:
                    return dict(seed=seed, action=k+1, reason=router.events[-1]['kind'],
                                retreat=router.events[-1].get('retreat', 0),
                                old_success=read(case / 'result.json')['native_success'])
                if changed:
                    assert k+1 == stop, (seed, start, k+1, stop)
        assert router.events == log['events'], (seed, router.events, log['events'])
    return None


def main(path):
    first = read(path)
    folder = q.EVALUATION / (REF + q.CABINET_PROTOCOL) / 'formal/A'
    assert len({r['seed'] for r in first}) == len(first) == 192
    output = {}
    for right in (False, True):
        diffs = [r for row in first if (r := replay(folder, row, right))]
        output['both' if right else 'prevent'] = dict(same=len(first)-len(diffs), differences=diffs)
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
