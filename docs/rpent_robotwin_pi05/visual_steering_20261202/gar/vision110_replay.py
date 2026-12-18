"""Recheck pull signals, replay a failed pull, or measure actual finger separation.

Use the original CPU replay environment. --root points to formal/A.
"""
import argparse
import contextlib
import io
import json
from pathlib import Path
import numpy as np
from vision110 import PullFeedback, release_risk, finger_joints
from vision108 import ObjectRGB
from vision109 import grasp_pose
from vision109_replay import HINT
from grasp108 import reach
from drawer_tools import functions
from right_open import right_open
from fixed_policy import observe
from chain109 import Release

HERE = Path(__file__).resolve().parent


def load_rgb(folder, tick=0):
    with np.load(folder / f"input-{tick:04}.npz") as data:
        return data["head"]


def pull_decision(folder):
    init = json.loads((folder / "initial.json").read_bytes())
    cal = json.loads((HERE / "vision107.json").read_bytes())["calibration"]
    gate = PullFeedback(load_rgb(folder), init["camera"], cal)
    with np.load(folder / "scorer.npz") as log:
        rows = log["step_xyz_tcp_grip_qpos"]
    for file in sorted(folder.glob("input-*.npz")):
        t = int(file.stem[6:])
        if t == 0:
            continue
        state = rows[t-1]
        cue = gate.check(load_rgb(folder, t), state[10:13], state[14])
        if cue:
            # Truth enters only after the RGB/robot-state decision.
            actual = init["xyz"][1][1] - state[5]
            return dict(seed=init["seed"], step=t, x=float(gate.tracker.initial[0]),
                        actual=float(actual), **cue)


def width_trial(api, seed, tip):
    with contextlib.redirect_stdout(io.StringIO()):
        ep = api["restore"](seed)
        task = ep.task
        robot = task.robot
        initial = finger_joints(robot)
        q = np.array(ep.env._robot_state(ep.sub)["qpos_target14"], float)
        for t, cmd in enumerate(reach(robot, q, tip, HINT), 1):
            task.take_action(cmd.copy(), action_type="qpos")
            if t == 64:
                break
        closed = finger_joints(robot)
    return dict(seed=seed, initial_mm=1000*initial.mean(), closed_mm=1000*closed.mean(),
                alert=release_risk(initial, closed))


def replay_prefix(api, folder, seed, step):
    ep = api["restore"](seed)
    task = ep.task
    origin = api["points"](task).copy()
    with np.load(folder / "scorer.npz") as data:
        log = data["step_xyz_tcp_grip_qpos"]
    elapsed, error = 0, 0.
    for line in (folder / "chunks.jsonl").read_text().splitlines():
        record = json.loads(line)
        start = record["start"]
        if start >= step:
            break
        with np.load(folder / f"input-{start:04}.npz") as data:
            actions = data["actions"][:min(step, record["end"]) - start]
        for command in actions:
            task.take_action(command.astype(np.float64), action_type="qpos")
            state = ep.env._robot_state(ep.sub)
            actual = np.r_[api["points"](task).ravel(), state["left_tcp_pose"][:3],
                           state["right_tcp_pose"][:3], state["left_gripper"],
                           state["right_gripper"], state["qpos_target14"]]
            error = max(error, float(np.abs(actual - log[elapsed, 1:]).max()))
            elapsed += 1
    assert elapsed == step and error < 1e-5
    return ep, origin, error


def retry(api, folder, cue, reference, ref_x, ramp, lift=False):
    """Replay to the trigger. Only reference motion and RGB-derived x drive the pull."""
    with contextlib.redirect_stdout(io.StringIO()):
        ep, origin, error = replay_prefix(api, folder, cue["seed"], cue["step"])
        task = ep.task
        bits = api["touched"](task, [task.object, task.cabinet])
        q = np.array(ep.env._robot_state(ep.sub)["qpos_target14"], float)
        start = q[7:].copy()
        pull = right_open(task.robot, cue["x"], ref_x, reference)
        result = dict(seed=cue["seed"], step=cue["step"], ramp=ramp, err=error,
                      first_mm=round(1000*cue["actual"], 2), held0=bool(bits()[0, 0] == 3), ok=False)
        for i in range(ramp):
            w = (i+1) / ramp
            q[7:] = (1-w)*start + w*pull[0]
            q[-1] = min(1., (i+1)/7.)
            task.take_action(q.copy(), action_type="qpos")
        for command in pull:
            q[7:] = command
            task.take_action(q.copy(), action_type="qpos")

        def now():
            return observe(task, ep.env._robot_state(ep.sub), api["points"](task), bits())

        obs = now()
        result.update(final_mm=round(float(1000*(origin[1, 1] - obs["xyz"][1, 1])), 2),
                      held1=bool(bits()[0, 0] == 3))
        if lift:
            fk, solve = functions(task.robot)
            goal = obs['left'].copy()
            goal[2] += .12
            start_q = obs['L'].copy()
            end_q = solve("left", goal, start_q)
            for tick in range(24):
                w = (tick+1)/24.
                q[:6] = start_q + w*w*(3.-2.*w)*(end_q-start_q)
                task.take_action(q.copy(), action_type="qpos")
            obs = now()
        # Existing placement controller still uses contacts and object position.
        try:
            controller = Release(obs, origin, *functions(task.robot), relax=True)
            for k in range(100):
                task.take_action(controller.step(obs).copy(), action_type="qpos")
                obs = now()
                if task.eval_success:
                    break
            result.update(ok=bool(task.eval_success), steps=cue["step"]+ramp+len(pull)+(24 if lift else 0)+k+1)
            if task.eval_success:
                for _ in range(200):
                    task.robot.set_gripper(1., "left")
                    task.scene.step()
                result["inside"] = bool(task.check_success())
        except Exception as exc:
            result["failure"] = str(exc)[:100]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--stage", type=Path, help="cabinet-priority directory for CPU replay")
    parser.add_argument("--ref", type=Path, help="seed/action pair list as used by chain109")
    parser.add_argument("--mode", choices=["pull", "retry", "width"], default="pull")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--lift", action="store_true", help="Lift 12 cm before resuming placement")
    args = parser.parse_args()
    folders = sorted(args.root.glob("seed-*"), key=lambda f: int(f.name[5:]))
    if args.mode != "pull":
        source = args.stage.parents[1] / "ops/cabinet_cpu_replay.py"
        api = dict(__name__="__main__", __file__=str(source))
        exec(compile(source.read_text().split('if __name__=="__main__":')[0], str(source), "exec"), api)
        api["enable"]()
    if args.mode == "width":
        finder = ObjectRGB.fit([load_rgb(f) for f in folders[:32]])
    if args.mode == "retry":
        reference = dict(json.loads(args.ref.read_bytes()))[0]
        ref_x = json.loads((folders[0] / "initial.json").read_bytes())["xyz"][1][0]
    for folder in folders[args.part::args.parts]:
        if args.mode == "width":
            init = json.loads((folder / "initial.json").read_bytes())
            pose = grasp_pose(load_rgb(folder), init["camera"], finder)
            print(json.dumps(width_trial(api, init["seed"], pose)), flush=True)
            continue
        cue = pull_decision(folder)
        if args.mode == "pull":
            print(json.dumps(cue), flush=True)
        elif cue and cue["retry"]:
            for ramp in ((32, 48) if args.lift else (0, 32, 48, 64)):
                print(json.dumps(retry(api, folder, cue, reference, ref_x, ramp, args.lift)), flush=True)


if __name__ == "__main__":
    main()
