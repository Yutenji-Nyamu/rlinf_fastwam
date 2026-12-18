"""Reproduce the first-call RGB retry experiment in the RoboTwin CPU environment.

python vision111_replay.py CABINET_PRIORITY FORMAL_A cabinet-train-origin192-v1.json
"""
from pathlib import Path
import sys, json, contextlib, io
import numpy as np
from vision111 import wrist_camera, grasp, retry_commands
from vision110_replay import replay_prefix
from vision109_replay import HINT


def test_first(api, folder, arm_hint, instruction):
    seed = int(folder.name[5:])
    rows = [json.loads(k) for k in (folder / 'chunks.jsonl').read_text().splitlines()]
    steps = [row['start'] for row in rows if 'regrasp' in row['route']]
    if not steps:
        return None
    step = steps[0]
    result = dict(seed=seed, step=step)
    with contextlib.redirect_stdout(io.StringIO()):
        ep, _, err = replay_prefix(api, folder, seed, step)
        result.update(prefix_err=err)
        task = ep.task
        robot = task.robot
        q = np.array(ep.env._robot_state(ep.sub)['qpos_target14'], float)
        camera = json.loads((folder / 'initial.json').read_bytes())['camera']
        link = next((k for k in robot.left_entity.get_links() if k.name == 'left_camera'))
        wrist = wrist_camera(link.get_pose().to_transformation_matrix().astype(float), camera['intrinsic_K'])
        with np.load(folder / 'input-0000.npz') as f:
            initial = f['head']
        with np.load(folder / f'input-{step:04}.npz') as f:
            target = grasp(instruction, f['head'], camera, f['wrists'][0], wrist, initial)
        if target is None:
            return dict(result, ok=False, action='reobserve')
        xyz = api['points'](task)[0].copy()
        both = api['touched'](task, [task.object, task.cabinet])
        result.update(tip=target.tolist(), error_mm=round(float(np.linalg.norm(target[:2] - xyz[:2]) * 1000), 2))
        n = 0
        for cmd in retry_commands(robot, q, target, arm_hint):
            task.take_action(cmd, action_type='qpos')
            n += 1
        mm = float(api['points'](task)[0, 2] - xyz[2]) * 1000
        held = bool(both()[0, 0] == 3)
        result.update(ok=held and mm > 80, steps=n, held=held, lift_mm=round(mm, 1))
    return result
if __name__ == '__main__':
    stage, root, bank = map(Path, sys.argv[1:4])
    source = stage.parents[1] / 'ops/cabinet_cpu_replay.py'
    api = dict(__name__='__main__', __file__=str(source))
    exec(compile(source.read_text().split('if __name__=="__main__":')[0], str(source), 'exec'), api)
    api['enable']()
    meta = json.loads(bank.read_bytes())['by_seed']
    for folder in sorted(root.glob('seed-*')):
        seed = str(int(folder.name[5:]))
        row = test_first(api, folder, HINT, meta[seed]['text'])
        if row:
            print(json.dumps(row), flush=True)
