"""Compare original cuRobo planning with its batched solver on identical inputs.
This replays independent recorded planner calls, not simultaneous live environments.
"""
import inspect
import json
import os
import time
from unittest.mock import patch

import numpy as np
import eeprobe186 as ee


def measure(task, step, root, n):
    import torch
    from robotwin.envs.robot.planner import CONFIGS, CuroboPose, JointState, MotionGenPlanConfig
    batch = CONFIGS.ROTATE_NUM
    assert n % batch == 0 and not task.robot.communication_flag
    side = task.robot.left_planner
    one, many = side.motion_gen, side.motion_gen_batch
    captured = []
    original = one.plan_single

    def capture(start, goal, config):
        captured.append((start.position.clone(), goal.position.clone(), goal.quaternion.clone(),
                         list(start.joint_names)))
        return original(start, goal, config)

    with patch.object(one, 'plan_single', capture):
        for j in range(3, n + 3):
            step(j)
    assert len(captured) == n and all(r[-1] == captured[0][-1] for r in captured)

    def request(group):
        start, pos, quat = (torch.cat([row[i] for row in group], dim=0) for i in range(3))
        return (JointState.from_position(start, joint_names=group[0][-1]),
                CuroboPose(pos, quat, normalize_rotation=False))

    def solve(solver, group):
        start, goal = request(group)
        cfg = MotionGenPlanConfig(max_attempts=10)
        solver.reset(reset_seed=True)
        if solver is one:
            result = solver.plan_single(start, goal, cfg)
            paths = [result.interpolated_plan]
        else:
            result = solver.plan_batch(start, goal, cfg)
            paths = result.get_paths()
        mask = result.success.cpu().flatten().tolist()
        assert len(group) == len(mask) == len(paths)
        return [(path.position.cpu().numpy().reshape(-1, 6).copy(),
                 path.velocity.cpu().numpy().reshape(-1, 6).copy()) if ok else None
                for path, ok in zip(paths, mask)]

    def run(width):
        torch.cuda.synchronize()
        tic = time.perf_counter()
        results = []
        for j in range(0, n, width):
            results.extend(solve(one if width == 1 else many, captured[j:j + width]))
        torch.cuda.synchronize()
        return results, time.perf_counter() - tic

    def compare(a, b):
        if a is None or b is None:
            return dict(success_equal=(a is b), exact=(a is b))
        p, v = a
        q, w = b
        return dict(success_equal=True, lengths=[len(p), len(q)],
                    exact=bool(np.array_equal(p, q) and np.array_equal(v, w)),
                    endpoint_rad=float(np.max(np.abs(p[-1] - q[-1]))),
                    joint_rad=float(np.max(np.abs(p - q))) if p.shape == q.shape else None,
                    velocity=float(np.max(np.abs(v - w))) if v.shape == w.shape else None)

    solve(one, captured[:1])
    solve(many, captured[:batch])
    a, t0 = run(1)
    b, t1 = run(batch)
    c, t2 = run(batch)
    d, t3 = run(1)
    original_scale = many.finetune_dt_scale
    per_plan_scale = MotionGenPlanConfig(max_attempts=10).finetune_dt_scale
    assert per_plan_scale is not None
    many.finetune_dt_scale = per_plan_scale
    e, t4 = run(batch)
    def repeated():
        torch.cuda.synchronize()
        start_time = time.perf_counter()
        out = [solve(many, [row]*batch)[0] for row in captured]
        torch.cuda.synchronize()
        return out, time.perf_counter()-start_time
    f, t5 = repeated()
    many.finetune_dt_scale = original_scale
    g, t6 = repeated()
    stats = dict(n=n, batch=batch, order=['single', 'batch', 'batch', 'single', 'scale_only', 'scale_and_repeat', 'repeat_only'],
                 single_scale=per_plan_scale, batch_scale=original_scale,
                 seconds=[t0, t1, t2, t3, t4, t5, t6], success=[sum(x is not None for x in r) for r in (a, b, c, d, e, f, g)],
                 peak_mib=torch.cuda.max_memory_reserved() / 2**20, tests={})
    for name, x, y in [('single_batch', a, b), ('single_repeat', a, d), ('batch_repeat', b, c),
                       ('aligned_scale', a, e), ('aligned_both', a, f), ('uniform_only', a, g)]:
        checks = [compare(i, j) for i, j in zip(x, y)]
        stats['tests'][name] = dict(exact=sum(r['exact'] for r in checks), rows=checks)
    (root/'compare.json').write_text(json.dumps(stats))
    print('results', stats['seconds'], stats['success'], flush=True)


if __name__ == '__main__':
    src = inspect.getsource(ee.run)
    scope = dict(vars(ee), measure=measure)
    exec(compile(src[:src.index('    cp=cProfile.Profile()')] +
                 '    measure(task, step, root, n)\n', '<batch-study>', 'exec'), scope)
    scope['run']()
    os._exit(0)
