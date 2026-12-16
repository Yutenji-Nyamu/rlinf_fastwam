"""Optional drawer evaluation fast path. Works only with put_object_cabinet."""
from pathlib import Path
import sys
import numpy as np


def make_check(task):
    opened = (task.robot.is_left_gripper_open if task.arm_tag == 'left'
              else task.robot.is_right_gripper_open)

    def check():
        if not opened():
            return False
        p = task.object.get_pose().p
        if not (.007 < p[2] - task.origin_z < .12):
            return False
        target = task.cabinet.get_functional_point(0)
        return np.all(abs(p[:2] - target[:2]) < np.array([.05, .05]))

    return check


def trial(folder):
    import sim_trial_twin as twin
    if twin.TASK != 'put_object_cabinet':
        raise ValueError(twin.TASK)
    instrument = twin.instrument

    def wrap(task, *args, **kwargs):
        task.check_success = make_check(task)
        return instrument(task, *args, **kwargs)

    twin.instrument = wrap
    try:
        twin.run(folder, 'TE', 'pool')
    finally:
        twin.instrument = instrument


def verify(folder, seeds):
    import json
    from cabinet_release75 import api, action_plan
    sim = api()
    for seed in seeds:
        source = sim['EVALUATION'] / f'cabinet-placement75-route-only-44500-cabinet-train-origin192-v1/formal/A/seed-{seed}'
        actions = action_plan(source)
        with np.load(source / 'scorer.npz') as f:
            reference = f['step_xyz_tcp_grip_qpos'][:, 1:7]
        expected = sim['read'](source / 'result.json')['native_success']
        ep = sim['restore'](seed)
        task = ep.task
        original = task.check_success
        fast = make_check(task)
        calls = 0

        def compare():
            nonlocal calls
            calls += 1
            a, b = original(), fast()
            if bool(a) != bool(b):
                raise AssertionError((seed, calls, a, b))
            return b

        task.check_success = compare
        points = []
        for cmd in actions:
            task.take_action(cmd.astype(np.float64), action_type='qpos')
            points.append(sim['points'](task).ravel().copy())
            if task.eval_success:
                break
        assert len(actions) == len(points) == len(reference)
        assert calls and bool(task.eval_success) == expected
        error = float(abs(np.stack(points) - reference).max())
        assert error == 0., (seed, error)
        result = dict(seed=seed, steps=len(points), calls=calls, success=expected, max_error=error)
        (folder / f'held-{seed}.json').write_text(json.dumps(result))
        print('HELD', result, flush=True)
        task.check_success = original
        ep.env.offload(clear_cache=True)


if __name__ == '__main__':
    if sys.argv[1] == 'verify':
        import os
        verify(Path(sys.argv[2]), [int(i) for i in sys.argv[3:]])
        os._exit(0)
    elif sys.argv[1] == 'TE':
        trial(Path(sys.argv[2]))
    else:
        raise ValueError(sys.argv[1])
