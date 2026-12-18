"""Replay only at a real regrasp request, using observations available at that time.

Call in the RoboTwin CPU environment. The policy prefix ends before the handoff
action. The continuation is generated in physics. Carry uses privileged feedback.
"""
from pathlib import Path
import sys
import numpy as np
import io, contextlib, json
from drawer_tools import functions
from chain110 import Carry
from fixed_policy import observe
from right_open import right_open
from vision110 import finger_joints
from vision107 import DrawerRGB
from vision111 import grasp, retry_commands, wrist_camera
cal = json.loads(Path(__file__).with_name('vision107.json').read_bytes())['calibration']


def visible_bread(left_rgb, centers, grip_command):
    """Positive evidence for a closed hand holding bread. Width in metres."""
    r, g, b = left_rgb.astype(float).transpose(2, 0, 1)
    golden = (r > 168) & (r - b > 65) & (g - b > 28) & (g > 108)
    ratio = float(golden.mean())
    width = float(np.sum(centers))
    return dict(ratio=round(ratio, 4), width_mm=round(width * 1000, 1), command=round(float(grip_command), 3), lift=bool(ratio > 0.01 and grip_command < 0.2 and (width > 0.02)))


def lift_current(robot, state):
    fk, ik = functions(robot)
    pose = np.array(robot.get_left_tcp_pose())
    pose[2] += 0.12
    q = ik('left', pose, state[:6])
    for t in np.linspace(0.0, 1.0, 32):
        cmd = state.copy()
        cmd[:6] = state[:6] + t * t * (3.0 - 2.0 * t) * (q - state[:6])
        yield cmd


class Smooth(Carry):
    """Change only the initial transfer interpolation. Keep knot times, replanning and release."""

    def draft(self, h=50):
        from scipy.interpolate import PchipInterpolator
        cmd = super().draft(h)
        if self.open is not None or self.revision is not None:
            return cmd
        times, targets = zip(*self.knots)
        curve = PchipInterpolator(times, targets)
        t = np.minimum(np.arange(self.i + 1, self.i + h + 1), times[-1])
        cmd[:, :6] = curve(t)
        return cmd


def handoff(api, folder, ep, instruction):
    """The scorer is read only for prefix error. Route, RGB and robot sensors decide takeover."""
    task = ep.task
    camera = json.loads((folder / 'initial.json').read_bytes())['camera']
    with np.load(folder / 'input-0000.npz') as f:
        initial = f['head']
    tracker = DrawerRGB(initial, camera, cal)
    trace = []
    cursor = 0
    err = 0.0
    with np.load(folder / 'scorer.npz') as log:
        poses = log['step_xyz_tcp_grip_qpos']
    for line in (folder / 'chunks.jsonl').read_text().splitlines():
        rec = json.loads(line)
        step = rec['start']
        assert cursor == step
        with np.load(folder / f'input-{step:04}.npz') as data:
            if 'regrasp' in rec['route']:
                head, left = (data['head'], data['wrists'][0])
                tracker_est = tracker.observe(head)
                pose = None
                extra = {}
                if 'bread' in instruction.lower():
                    q = ep.env._robot_state(ep.sub)['qpos_target14']
                    cue = visible_bread(left, finger_joints(task.robot), q[6])
                    trace.append(dict(t=step, **cue))
                    ready = cue['lift']
                else:
                    link = next((k for k in task.robot.left_entity.get_links() if k.name == 'left_camera'))
                    wc = wrist_camera(link.get_pose().to_transformation_matrix().astype(float), camera['intrinsic_K'])
                    pose = grasp(instruction, head, camera, left, wc, initial)
                    ready = pose is not None
                    if ready and 'card' in instruction.lower():
                        blank = np.full_like(head, 255)
                        head_only = grasp(instruction, head, camera, blank, wc, blank)
                        wrist_only = grasp(instruction, blank, camera, left, wc, blank)
                        extra = dict(head_only_same=bool(np.array_equal(head_only, pose)), wrist_only_found=wrist_only is not None)
                if ready:
                    return (step, pose, tracker, tracker_est['travel'], dict(prefix_err=err, cues=trace, **extra))
            actions = data['actions'][:rec['end'] - step]
        for command in actions:
            task.take_action(command.astype(float), action_type='qpos')
            s = ep.env._robot_state(ep.sub)
            actual = np.r_[api['points'](task).ravel(), s['left_tcp_pose'][:3], s['right_tcp_pose'][:3], s['left_gripper'], s['right_gripper'], s['qpos_target14']]
            err = max(err, float(np.max(abs(actual - poses[cursor, 1:]))))
            cursor += 1
    raise ValueError('no visual handoff')


def test(api, folder, ref, instruction, ref_x, variant):
    """RGB retry, RGB drawer check, then Carry with privileged object and contact feedback."""
    seed = int(folder.name[5:])
    result = dict(seed=seed, success=False)
    with contextlib.redirect_stdout(io.StringIO()):
        ep = api['restore'](seed)
        task = ep.task
        robot = task.robot
        state = lambda: ep.env._robot_state(ep.sub)
        origin = api['points'](task).copy()
        step, target, tracker, travel, extra = handoff(api, folder, ep, instruction)
        result.update(step=step, **extra)
        q = np.array(state()['qpos_target14'], float)
        try:
            result.update(rgb_travel=round(travel * 1000, 1))
            xy = api['points'](task)[0].copy()
            bits = api['touched'](task, [task.object, task.cabinet])
            obs = lambda: observe(task, state(), api['points'](task), bits())
            result.update(finger=np.round(finger_joints(robot) * 1000, 1).tolist(), start_q=round(float(q[6]), 3), held0=bool(bits()[0, 0] == 3))
            if target is None:
                commands = lift_current(robot, q)
            else:
                commands = retry_commands(robot, q, target, ref[60][:6])
            for i, cmd in enumerate(commands):
                task.take_action(cmd.copy(), action_type='qpos')
            o = obs()
            result.update(pick=i + 1, lift=round(float(o['xyz'][0, 2] - xy[2]) * 1000, 1), held=bool(o['contacts'][0, 0] == 3))
            n = step + i + 1
            if travel < 0.125:
                right = right_open(robot, tracker.initial[0], ref_x, ref)
                for r in right:
                    cmd[7:] = r
                    task.take_action(cmd.copy(), action_type='qpos')
                    n += 1
            o = obs()
            result.update(placed_start=n, held2=bool(o['contacts'][0, 0] == 3), travel=round(float(origin[1, 1] - o['xyz'][1, 1]) * 1000, 1))
            trial = Smooth if variant == 'all' else Carry
            ctrl = trial(o, origin, *functions(robot))
            for t in range(100):
                cmd = ctrl.step(o)
                task.take_action(cmd.copy(), action_type='qpos')
                n += 1
                o = obs()
                if task.eval_success:
                    break
            result.update(success=bool(task.eval_success), end=n, released=ctrl.open, reason=ctrl.reason, delta=np.round((o['xyz'][0] - o['xyz'][1]) * 1000, 1).tolist())
            if task.eval_success:
                for _ in range(200):
                    task.robot.set_gripper(1.0, 'left')
                    task.scene.step()
                result['settled'] = bool(task.check_success())
        except Exception as exc:
            result['cause'] = repr(exc)[:150]
    return result


def check_actor(api, folder, seed):
    """Audit the cue against both-finger contacts in the original policy logs."""
    with contextlib.redirect_stdout(io.StringIO()):
        ep = api['restore'](seed)
        task = ep.task
        bits = api['touched'](task, [task.object, task.cabinet])
        elapsed = 0
        err = 0.0
        rows = []
        with np.load(folder / 'scorer.npz') as log:
            poses = log['step_xyz_tcp_grip_qpos']
        for line in (folder / 'chunks.jsonl').read_text().splitlines():
            rec = json.loads(line)
            step = rec['start']
            assert elapsed == step
            with np.load(folder / f'input-{step:04}.npz') as data:
                cue = visible_bread(data['wrists'][0], finger_joints(task.robot), ep.env._robot_state(ep.sub)['qpos_target14'][6])
                rows.append(dict(t=step, **cue, held=bool(bits()[0, 0] == 3)))
                acts = data['actions'][:rec['end'] - step]
            for cmd in acts:
                task.take_action(cmd.astype(float), action_type='qpos')
                err = max(err, float(np.max(abs(api['points'](task).ravel() - poses[elapsed, 1:7]))))
                elapsed += 1
        return dict(seed=seed, states=rows, max_mm=err * 1000)


def run(stage, demos, variant='all', part=0, parts=1):
    p = stage.parents[1]
    path = p / 'ops/cabinet_cpu_replay.py'
    api = dict(__name__='__main__', __file__=str(path))
    exec(compile(path.read_text().split('if __name__=="__main__":')[0], str(path), 'exec'), api)
    api['enable']()
    ref = dict(json.loads(demos.read_bytes()))[0]
    bank = json.loads((p / 'public/cabinet-train-origin192-v1.json').read_bytes())['by_seed']
    ref_x = bank['0']['initial_xyz'][1][0]
    root = api['EVALUATION'] / 'cabinet-joint93-mix108b-36000-40000-34500-cabinet-train-origin192-v1/formal/A'
    if variant == 'phones':
        from itertools import islice
        from vision108 import inputs, ObjectRGB
        from chain109 import episode
        from grasp110 import grasp_pose
        root = api['EVALUATION'] / 'cabinet-placement75-early-36000-cabinet-train-origin192-v1/formal/A'
        finder = ObjectRGB.fit([h for _, h, _, _ in islice(inputs(root), 32)])
    for folder in sorted(root.glob('seed-*'))[part::parts]:
        seed = int(folder.name[5:])
        instruction = bank[str(seed)]['text']
        if variant == 'bread':
            if 'bread' not in instruction.lower():
                continue
            row = check_actor(api, folder, seed)
        elif variant == 'phones':
            if 'phone' not in instruction.lower():
                continue
            with np.load(folder / 'input-0000.npz') as inp:
                target = grasp_pose(inp['head'], json.loads((folder / 'initial.json').read_bytes())['camera'], finder)
            row = episode(api, seed, target, ref, ref_x, folder, cal, 'lift', controller=Smooth)
        else:
            if not any(('regrasp' in json.loads(k)['route'] for k in (folder / 'chunks.jsonl').read_text().splitlines())):
                continue
            row = test(api, folder, ref, instruction, ref_x, variant)
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    import argparse
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('stage', type=Path)
    arg.add_argument('demos', type=Path)
    arg.add_argument('variant', choices=['linear', 'all', 'bread', 'phones'])
    arg.add_argument('--part', type=int, default=0)
    arg.add_argument('--parts', type=int, default=1)
    run(**vars(arg.parse_args()))
