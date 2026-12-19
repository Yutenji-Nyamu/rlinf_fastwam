"""Fast unit tests and an optional no-render CPU replay test in the AP environment.

python test_planner119.py
python test_planner119.py --replay /path/to/ops/cabinet_cpu_replay.py /path/to/formal/A 0 53
"""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import unittest

import numpy as np
from planner119 import Planner, calibration, prefix, select, transfer


def prefix_plan(step, budget, jaw=1., **changes):
    points = dict.fromkeys(('approach', 'pick', 'lift', 'front', 'align', 'pull'), np.zeros(6))
    points.update(changes)
    phase, events = prefix(step, points, {'right_gripper': jaw})
    return select(phase, budget, events)


class TestPlanner(unittest.TestCase):
    def test_free(self):
        self.assertEqual(Planner(None).plan(None, 0)['goals'], [])
        self.assertEqual(calibration()[1].background.shape, (128, 115, 3))

    def test_fixed_clock(self):
        self.assertEqual([prefix_plan(t, 4)['available'] for t in range(0, 200, 50)], [3, 1, 4, 1])
        for k in range(5):
            row = prefix_plan(100, k)
            actual = [(g['role'], g['slot'], g['offset']) for g in row['goals']]
            self.assertEqual(actual, [('align', 29, 7), ('grab_end', 45, 13), ('front', 16, 7),
                                      ('grab_start', 31, 13)][:k])
        self.assertEqual(prefix_plan(100, 4, jaw=.1)['available'], 1)
        self.assertEqual(prefix_plan(100, 4, front=None)['available'], 3)
        self.assertEqual(prefix_plan(100, 4, align=None)['available'], 1)
        self.assertEqual(prefix_plan(0, 4, pick=None)['available'], 1)
        self.assertEqual(prefix_plan(150, 4, pull=None)['available'], 0)

    def test_release_gate(self):
        init = np.array([[0, .2, .75], [0., .16, .76]])
        obs = dict(xyz=init.copy(), left=np.array([0., 0., .84]), grip=[0., 0.],
                   contacts=np.array([[3, 0], [0, 3]]))
        self.assertEqual(transfer(250, obs, init, None, {}), ('not_open', []))
        obs['xyz'][:] = [[0., 0., .83], [0., 0., .76]]
        phase, events = transfer(250, obs, init, None, {})
        self.assertEqual(phase, 'release')
        self.assertEqual(select(phase, 1, events)['goals'][0]['role'], 'release_end')
        obs['contacts'][0, 0] = 1
        self.assertEqual(transfer(250, obs, init, None, {}), ('not_held', []))

    def test_training_mask(self):
        import label114
        folder = Path(label114.__file__).parent
        train = json.loads((folder / 'label114.json').read_bytes())
        index = json.loads((folder / 'index112.json').read_bytes())
        total = 0
        for demo, meta in zip(train['events'], index['episodes']):
            spans = demo['spans']
            grouped = label114.labels(spans)
            events = [(slot, name, np.zeros(ch.stop - ch.start))
                      for ch, group in zip(label114.CHANNELS, grouped) for slot, name in group]
            starts = np.arange(meta['starts'])
            for k in range(5):
                expected = label114.draw_mask(spans, starts, k)
                mask = np.zeros_like(expected)
                for t in starts:
                    row = select('demo', k, [(slot-t, name, val) for slot, name, val in events])
                    self.assertEqual(len(row['goals']), min(k, row['available']))
                    for goal in row['goals']:
                        i = goal['offset']
                        mask[t, goal['slot']-1, i:i+len(goal['values'])] = True
                np.testing.assert_array_equal(mask, expected)
            total += len(starts)
        self.assertEqual(total, 13460)


def replay(api, root, seed):
    """Use archived actions only to advance physics AFTER making the current decision."""
    case = root / f'seed-{seed}'
    ep = api['restore'](seed)
    ep.meta = json.loads((case / 'initial.json').read_bytes())['camera']
    ep.step = 0
    with np.load(case / 'input-0000.npz') as data:
        head = data['head']
    with np.load(case / 'scorer.npz') as data:
        log = data['step_xyz_tcp_grip_qpos']

    def snapshot():
        robot = ep.task.robot
        return np.r_[api['points'](ep.task).ravel(), robot.left_entity.get_qpos(),
                     robot.right_entity.get_qpos(), ep.task.take_action_cnt]

    plan = Planner(ep)
    rows = []
    for line in (case/'chunks.jsonl').read_text().splitlines():
        ch = json.loads(line)
        with np.load(case / f"input-{ch['start']:04}.npz") as f:
            actions = f["actions"][:ch['end']-ch['start']]
        for a in actions:
            if ep.step % 50 == 0:
                before = snapshot()
                state = ep.env._robot_state(ep.sub)
                obs = dict(views={'head': {'rgb': head}} if ep.step == 0 else {}, robot_state=state)
                row = plan.plan(obs, 4)
                rows.append([row['phase'], row['available']])
                for k in range(5):
                    sub = plan.plan(obs, k)
                    assert sub['goals'] == row['goals'][:k]
                    assert len(sub['goals']) == min(k, sub['available'])
                    json.dumps(sub, allow_nan=False)
                np.testing.assert_array_equal(before, snapshot())
            ep.task.take_action(a.astype(np.float64), action_type="qpos")
            state = ep.env._robot_state(ep.sub)
            actual = np.r_[api['points'](ep.task).ravel(), state['left_tcp_pose'][:3],
                           state['right_tcp_pose'][:3], state['left_gripper'],
                           state['right_gripper'], state['qpos_target14']]
            np.testing.assert_allclose(actual, log[ep.step, 1:], atol=1e-5, rtol=0)
            ep.step += 1
    assert ep.step == len(log)
    return dict(seed=seed, steps=ep.step, phases=rows)


if __name__ == '__main__':
    if sys.argv[1:2] != ['--replay']:
        unittest.main()
    p, root = map(Path, sys.argv[2:4])
    api = dict(__name__='__main__', __file__=str(p))
    exec(compile(p.read_text().split('if __name__=="__main__":')[0], str(p), 'exec'), api)
    api['enable']()
    for seed in sys.argv[4:]:
        with contextlib.redirect_stdout(io.StringIO()):
            result = replay(api, root, int(seed))
        print(json.dumps(result), flush=True)
    os._exit(0)
