"""Time one H50 on the two installed RoboTwin entry points, outside scored runs."""
from collections import Counter
from copy import copy
from hashlib import sha256
import inspect
import os
import json
from pathlib import Path
import sys
import time

import numpy as np

if Path(__file__).parent.name=="src" and Path(__file__).parent.parent.name=="accel59":
    sys.path.append(str(Path(__file__).resolve().parents[4]/"ops"))

from size_runtime import B, EVALUATION, setting

TASK = os.environ.get("SIM_TWIN_TASK", "put_object_cabinet")
if TASK == "put_object_cabinet":
    SRC = EVALUATION / "cabinet-base-cabinet-train-origin192-v1/formal/A"
    BANK = B / "public/cabinet-train-origin192-v1.json"
elif TASK == "size":
    SRC = EVALUATION / "base-train-origin192-v1/formal/A"
    BANK = B / "public/size-train-origin192-v1.json"
else:
    raise ValueError(TASK)


def tape(path):
    """One observation, one frozen policy revision, eight recorded noise seeds."""
    from size_policy_service import SizePolicy, batched_pi05
    folder = SRC / "seed-0"
    initial = json.loads((folder / "initial.json").read_bytes())
    with np.load(folder / "input-0000.npz", allow_pickle=False) as a:
        obs = dict(main_images=a["model_head"][None], wrist_images=a["wrists"][None],
                   extra_view_images=None, states=a["state"][None], task_descriptions=[initial["goal"]])
    seeds = [int.from_bytes(sha256(f"sim56:{i}".encode()).digest()[:8], "big") % (2**63-1) for i in range(8)]
    service = SizePolicy(Path(initial["checkpoint"]), Path(setting("--pi05-rlinf-repo")),
                         0, 8, 0, path / "policy.jsonl")
    try:
        requests = [dict(obs, **{batched_pi05.REQUEST_KEY: dict(seed=0, call=0, noise_seed=v)}) for v in seeds]
        actions = np.stack([r["action"] for r in service._predict_group(requests)])
        if actions.shape != (8, 50, 14) or not np.isfinite(actions).all():
            raise ValueError("Invalid group")
        np.savez(path / "group.npz", actions=actions, noise=seeds)
    finally:
        service.batches.close()


def instrument(task, route, change, profile=False):
    # RoboScope-Kit install_fast_control_loop, adapted to the two RLinf methods.
    # The first call after scene.step is ALWAYS _update_render, also on a terminal tick.
    method = task.take_action if route == "TE" else task.gen_sparse_reward_data
    code = "\n".join(s.strip() for s in inspect.getsource(method).splitlines())
    if (code.count("self.scene.step()") != 1 or "self.scene.step()\nself._update_render()" not in code
            or task.render_freq or task.crazy_random_light or getattr(task, "eval_video_path", None)):
        raise RuntimeError("Expected the pinned clean, non-video timing loop")
    robot = task.robot
    force, render, success = robot._entity_qf, task._update_render, task.check_success
    seen = set()
    counts = Counter()
    timer = Counter()

    def passive(entity):
        counts["force_requested"] += 1
        if change in ("force", "paired", "pool", "setup", "pool_engine", "setup_engine") and id(entity) in seen:
            return
        seen.add(id(entity))
        counts["force_computed"] += 1
        return force(entity)

    def sync():
        if seen:
            counts["physics_ticks"] += 1
            seen.clear()
            if change in ("defer", "paired", "pool", "setup", "pool_engine", "setup_engine"):
                return
        counts["render_sync"] += 1
        return render()

    def check():
        result = success()
        counts["score_checks"] += 1
        if result and not counts["first_success_tick"]:
            counts["first_success_tick"] = counts["score_checks"]
        return result

    def timed(fn, key):
        def call(*args, **kwargs):
            t0 = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                timer[key] += time.perf_counter() - t0
        return call

    # One lane samples the caller's wall time. Sums across concurrent lanes are not elapsed time.
    robot._entity_qf = timed(passive, "passive") if profile else passive
    task._update_render = timed(sync, "render_sync") if profile else sync
    task.check_success = timed(check, "scores") if profile else check
    for planner in (robot.left_mplib_planner, robot.right_mplib_planner):
        planner.TOPP = timed(planner.TOPP, "topp")
    return counts, timer


def run(folder, route, change):
    import size_eval_episode as sensor
    import size_sort_replay_trial as trial
    rank = int(os.environ.get("SIM_REPLAY_SHARD","0"))
    assert 0 <= rank < 4
    bank = json.loads(BANK.read_bytes())["seeds"]
    seeds = bank[12*rank:12*rank+12]
    if route == "TG":
        with np.load(folder.parent / "group.npz", allow_pickle=False) as a:
            group = a["actions"]
        seeds = [bank[rank]] * 8

    source = sensor.Episode
    lanes = iter(range(len(seeds)))

    def instance(args, seed):
        args = copy(args)
        i = next(lanes)
        args.output = folder / f"lane-{i}"
        if os.environ.get("SIM_BENCH_TRACE"):
            from sim_profile_build import create
            episode = create(source, args, seed, i, folder, change)
        else:
            episode = source(args, seed)
        if TASK != "size" and episode.task_name != TASK:
            raise ValueError(episode.task_name)
        episode.trial_lane = i
        return episode

    def replay(ep):
        if route == "TG":
            actions = group[ep.trial_lane]
        else:
            with np.load(SRC / f"seed-{ep.seed}/input-0000.npz", allow_pickle=False) as f:
                actions = f["actions"]
        assert actions.shape == (50, 14)
        counts, timers = instrument(ep.task, route, change, ep.trial_lane == 0)
        states, pixels, scores = sha256(), sha256(), sha256()

        def emit(h, v):
            a = np.ascontiguousarray(v)
            if a.dtype.hasobject:
                raise ValueError("Unserializable sample")
            h.update(str((a.shape, a.dtype.str)).encode())
            h.update(a.tobytes())

        def state():
            r = ep.env._robot_state(ep.sub)
            for key in ("qpos_target14", "left_tcp_pose", "right_tcp_pose"):
                emit(states, r[key])
            for arm in (ep.task.robot.left_entity, ep.task.robot.right_entity):
                emit(states, arm.get_qpos())
                emit(states, arm.get_qvel())
            emit(states, sensor.points(ep.task))
            if TASK == "put_object_cabinet":
                from cabinet_slots import handle_position
                emit(states, handle_position(ep.task))
                emit(states, ep.task.object.get_pose().q)
            emit(scores, [ep.task.take_action_cnt, int(ep.task.eval_success)])

        def frame():
            obs, _ = ep.observe()
            for cam in ("head", "left_wrist", "right_wrist"):
                emit(pixels, obs["views"][cam]["rgb"])

        state()
        frame()
        start = time.monotonic()
        if route == "TE":
            for a in actions:
                ep.task.take_action(a.astype(np.float64), action_type="qpos")
                state()
                if ep.task.eval_success:
                    break
            frame()
        else:
            # Same RPC-free training environment call, including the real final observation.
            out = ep.sub.step(actions)
            timers["env_step"] = time.monotonic()-start
            state()
            for key in ("reward", "terminated", "truncated"):
                emit(scores, out[key])
            for key, v in sorted(out["obs"].items()):
                if isinstance(v, np.ndarray):
                    emit(pixels if v.ndim >= 3 else states, v)
            frame()
        if not counts["physics_ticks"] or counts["score_checks"] != counts["physics_ticks"]:
            raise RuntimeError(f"Unexpected step ordering {counts}")
        return dict(seed=ep.seed, member=ep.trial_lane, steps=ep.task.take_action_cnt,
                    success=bool(ep.task.eval_success), first_success_tick=counts["first_success_tick"],
                    physics_ticks=counts["physics_ticks"], checks=counts["score_checks"],
                    counts=dict(counts), timers=dict(timers), goal=ep.goal, seconds=time.monotonic()-start,
                    actions=sha256(actions.tobytes()).hexdigest(), rgb=pixels.hexdigest(),
                    state=states.hexdigest(), scores=scores.hexdigest())

    sensor.Episode = instance
    trial.replay = replay
    trial.SRC, trial.BANK = SRC, BANK
    sort_eval = route == "TE" and TASK == "size"
    trial.worker(folder, 0, sort_eval, seeds, 3 if sort_eval or (route == "TE" and change in ("pool","pool_engine")) else 0)


if __name__ == "__main__":
    if sys.argv[1] == "tape":
        tape(Path(sys.argv[2]))
    else:
        run(Path(sys.argv[2]), sys.argv[1], sys.argv[3])
