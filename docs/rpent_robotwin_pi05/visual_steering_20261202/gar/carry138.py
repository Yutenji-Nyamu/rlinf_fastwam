"""Native CPU counterfactual at the first post-200 left-jaw opening command."""
import contextlib
import gc
import io
import json
import os
from pathlib import Path
import sys

import numpy as np
from cabinet_preview75 import api
from chain110 import Carry, Tilt
from drawer_tools import functions, give_targets
from fixed_policy import observe


def read(path):
    return json.loads(path.read_bytes())


def one(sim, folder, seed, controller):
    case = folder / f"seed-{seed}"
    initial = read(case / "initial.json")
    result = read(case / "result.json")
    assert initial["limit"] == 700 and result["steps"] <= 700
    with np.load(case / "scorer.npz", allow_pickle=False) as data:
        truth = data["step_xyz_tcp_grip_qpos"]
    ep = sim["restore"](seed)
    task = ep.task
    contacts = sim["touched"](task, [task.object, task.cabinet])
    origin = sim["points"](task).copy()
    err = float(np.max(np.abs(origin - np.asarray(initial["xyz"]))))

    def current():
        return observe(task, ep.env._robot_state(ep.sub), sim["points"](task), contacts())

    def snapshot(obs):
        obj, drawer = obs["xyz"]
        return dict(error_xy_mm=np.round((obj[:2] - drawer[:2]) * 1000, 2).tolist(),
                    lift_mm=round(float(obj[2] - origin[0, 2]) * 1000, 3),
                    drawer_mm=round(float(origin[1, 1] - drawer[1]) * 1000, 2),
                    left_contact=int(obs["contacts"][0, 0]), right_contact=int(obs["contacts"][1, 1]),
                    jaw=round(float(obs["grip"][0]), 5), blocked=bool(obs["blocked"]))

    def prefix_actions():
        for start in range(0, initial["limit"], 50):
            with np.load(case / f"input-{start:04d}.npz", allow_pickle=False) as data:
                yield from data["actions"].astype(float)

    for n, cmd in enumerate(prefix_actions()):
        if n >= 200 and cmd[6] > .05:
            break
        task.take_action(cmd.copy(), action_type="qpos")
        state = ep.env._robot_state(ep.sub)
        actual = np.r_[task.take_action_cnt, sim["points"](task).ravel(),
                       state["left_tcp_pose"][:3], state["right_tcp_pose"][:3],
                       state["left_gripper"], state["right_gripper"], state["qpos_target14"]]
        err = max(err, float(np.abs(actual - truth[n]).max()))
        if err > 1e-5 or task.eval_success:
            raise RuntimeError((seed, n + 1, err))
    else:
        raise ValueError("No release command")
    assert task.take_action_cnt == n
    obs = current()
    intervene = bool(np.max(np.abs(obs["xyz"][0, :2] - obs["xyz"][1, :2])) > .06)
    row = dict(seed=seed, original_steps=result["steps"], original_success=result["native_success"], prefix=n,
               max_error=err, withheld_step=n+1, withheld_jaw=round(float(cmd[6]), 6),
               start=snapshot(obs), triggered=intervene, added=0, success_at=None)
    if not intervene:
        return row
    row["rule"] = give_targets(obs, origin)[0]
    right = obs["q"][7:].copy()
    try:
        ctrl = controller(obs, origin, *functions(task.robot))
        for j in range(1, initial["limit"] - n + 1):
            action = ctrl.step(obs)
            assert np.array_equal(action[7:], right)
            task.take_action(action.copy(), action_type="qpos")
            obs = current()
            row["added"] = j
            if task.eval_success:
                row["success_at"] = n + j
                break
        row.update(release_at=n+ctrl.open if ctrl.open else None,
                   revision_at=n+ctrl.revision if ctrl.revision else None,
                   revision=ctrl.reason)
    except ValueError as exc:
        row["planner_stop"] = str(exc)
    row["end"] = snapshot(obs)
    assert task.take_action_cnt == n + row["added"]
    return row


if __name__ == "__main__":
    assert len(os.sched_getaffinity(0)) == 1 and not os.environ.get("CUDA_VISIBLE_DEVICES")
    sim = api()
    root = Path(sys.argv[1]) / "guided-selection"
    specs = {(x["step"], x["budget"]): x for x in read(root / "candidates.json")}
    seeds = [61, 1258, 1692, 1471, 1805, 1519]
    main_run = specs[44000, 0]
    assert sorted(seeds) == sorted(read(root / (main_run["label"] + ".json"))["failed"])
    cases = [(44000, 0, seed, Carry) for seed in seeds]
    extra = [(50000, 1, 61, Carry), (44000, 0, 61, Tilt), (50000, 1, 61, Tilt)]
    rows = []
    for step, k, seed, controller in (extra if "--extra" in sys.argv else cases + extra):
        folder = root / "rollouts" / specs[step, k]["label"] / "formal/A"
        with contextlib.redirect_stdout(io.StringIO()):
            r = one(sim, folder, seed, controller)
        rows.append(dict(step=step, k=k, controller=controller.__name__, **r))
        gc.collect()
        print("ROW138" + json.dumps(rows[-1]), flush=True)
    print("RESULT138" + json.dumps(dict(rows=rows)), flush=True)
    os._exit(0)
