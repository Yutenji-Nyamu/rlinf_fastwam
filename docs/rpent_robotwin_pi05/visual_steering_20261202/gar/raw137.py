"""Read-only CPU probe of the 44k GAR sampler, using saved four-goal-budget requests.

Run in the same inference environment as gar_policy_test119.py. Supply the
gar117 evaluation directory. Add --self for the matched single-pose trial
or --place for the two same-observation placement action blocks. Run
--replay with the JSONL from --place in the single-core cabinet CPU environment.
The sampler probe does not simulate. Only --replay runs local physics. No policy changes.
"""
import json
import os
from pathlib import Path
import sys


def replay_blocks(root, blocks):
    import contextlib
    import gc
    import io
    import numpy as np
    from cabinet_preview75 import api

    assert len(os.sched_getaffinity(0)) == 1 and not os.environ.get("CUDA_VISIBLE_DEVICES")
    sim = api()
    selection = root / "guided-selection"
    spec = next(s for s in json.loads((selection / "candidates.json").read_bytes())
                if s["step"] == 44000 and s["budget"] == 4)

    def simulate(actions, prefix):
        ep = sim["restore"](seed)
        task = ep.task
        err, x, win = 0.0, {}, None
        for i, cmd in enumerate(actions):
            task.take_action(cmd.copy(), action_type="qpos")
            xyz = sim["points"](task)
            if i < prefix:
                st = ep.env._robot_state(ep.sub)
                actual = np.r_[xyz.ravel(), st["left_tcp_pose"][:3], st["right_tcp_pose"][:3],
                               st["left_gripper"], st["right_gripper"], st["qpos_target14"]]
                err = max(err, float(np.abs(actual - truth[i, 1:]).max()))
                assert err <= 1e-5
            if i + 1 in (200, 235, 236, 250, len(actions)):
                x[i+1] = round(float(xyz[0, 0] - xyz[1, 0]) * 1000, 3)
            if task.eval_success:
                win = i + 1
                break
        return dict(verified_steps=prefix, max_abs_error=err, success_at=win, offset_x_mm=x)

    for row in blocks:
        seed = row["seed"]
        folder = selection / "rollouts" / spec["label"] / "formal/A" / f"seed-{seed}"
        with np.load(folder / "scorer.npz") as saved:
            truth = saved["step_xyz_tcp_grip_qpos"]
        tape = []
        for chunk in map(json.loads, (folder / "chunks.jsonl").read_bytes().splitlines()):
            with np.load(folder / f"input-{chunk['start']:04d}.npz") as saved:
                tape.extend(saved["actions"][:chunk["end"]-chunk["start"]])
        assert len(tape) == len(truth) and len(tape) >= 250
        free, guided = (np.asarray(row[k]) for k in ("free", "guided"))
        assert free.shape == guided.shape == (50, 14)
        diff = np.abs(guided - free)
        left = np.rad2deg(np.delete(diff[:, :6], 35, axis=0))
        result = dict(seed=seed, horizon=len(tape), left_other_mae_deg=float(left.mean()),
                      left_other_max_deg=float(left.max()),
                      left_pre_mae_deg=float(left[:35].mean()),
                      right_mae_deg=float(np.rad2deg(diff[:, 7:13]).mean()),
                      gripper_mae=float(diff[:, [6, 13]].mean()),
                      left_grip_free_guided={i: [round(float(a[i-201, 6]), 5) for a in (free, guided)]
                                             for i in (235, 236, 241, 246, 250)})
        names = ["archived", "free", "guided"]
        if seed == 61:
            names.extend(["free_with_target", "guided_with_free_pose"])
            names.extend(["free_with_guided_grip", "guided_with_free_grip"])
        for name in names:
            commands = np.asarray(tape, float).copy()
            if name.startswith("free"):
                commands[200:250] = free
            elif name.startswith("guided"):
                commands[200:250] = guided
            if name == "free_with_target":
                commands[235, :6] = guided[35, :6]
            elif name == "guided_with_free_pose":
                commands[235, :6] = free[35, :6]
            elif name == "free_with_guided_grip":
                commands[200:250, 6] = guided[:, 6]
            elif name == "guided_with_free_grip":
                commands[200:250, 6] = free[:, 6]
            with contextlib.redirect_stdout(io.StringIO()):
                result[name] = simulate(commands, len(tape) if name == "archived" else 200)
            gc.collect()
        print("PLACE137" + json.dumps(result), flush=True)


if __name__ == "__main__" and "--replay" in sys.argv:
    source = Path(sys.argv[sys.argv.index("--replay") + 1])
    replay_blocks(Path(sys.argv[1]), [json.loads(s) for s in source.read_bytes().splitlines() if s.startswith(b'{"seed":')])
    os._exit(0)


os.environ.update(CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="none",
                  TORCH_COMPILE_DISABLE="1", TORCHDYNAMO_DISABLE="1", JAX_PLATFORMS="cpu",
                  OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", GAR_BUDGET="4")

import numpy as np
import torch
import gar_policy119 as policy

sys.path.insert(0, str(policy.GAR))
import bridge116 as gar
from omegaconf import OmegaConf
from openpi.models.model import Observation
from rlinf.models.embodiment.openpi import get_model
from size_prompts import load_policy_prompts, resolve_policy


WINDOWS = [(553, 0), (514, 0), (1258, 200), (61, 200), (1176, 0),
           (679, 0), (859, 0), (889, 0), (281, 0), (1008, 0), (1258, 0), (61, 0)]
MODES = ("free", "guided", "unmask_q6", "q6_noise_plus_one")


def rounded(x):
    return np.asarray(x, float).round(5).tolist()


def sample(net, obs, noise, goals, known):
    seen = []
    with net.action_in_proj.register_forward_pre_hook(lambda _, x: seen.append(x[0][..., :14].clone())):
        out = gar._call(net, goals, known, lambda m: m.sample_actions(
            obs, noise=noise, mode="eval", compute_values=False))
    assert len(seen) == 10 and all(torch.equal(v[known], goals[known]) for v in seen)
    before = out["actions"]
    after = gar.impose(before, goals, known)
    def decode(x):
        return net.output_transform({"actions": x.clone(), "state": obs.state})["actions"].double().numpy()
    a, b = decode(before), decode(after)
    assert np.isfinite(a).all() and np.array_equal(a[~known.numpy()], b[~known.numpy()])
    return a, b, out


def self_trial(net, obs, noise, goals, ix, seed, start):
    # One left-arm pose only. Row zero repeats the autonomous control at identical width.
    mask = torch.zeros_like(goals, dtype=torch.bool)
    _, free, result = sample(net, obs, noise, goals, mask)
    mask[1:, ix, :6] = True
    autonomous = result["actions"][0, ix, :6]
    goals[2, ix, 5] = autonomous[5]
    goals[3, ix, :6] = autonomous
    a, b, _ = sample(net, obs, noise, goals, mask)
    assert np.array_equal(b[0], free[0]) and np.array_equal(b[3, ix, :6], free[0, ix, :6])
    rows = {}
    for k, name in enumerate(("free", "planner", "planner_with_free_q6", "free_pose")):
        err = np.rad2deg(abs(b[k, :ix, :6] - b[0, :ix, :6]))
        sl = slice(ix-1, ix+2)
        rows[name] = dict(wrist_deg=rounded(np.rad2deg(b[k, sl, 5])),
                          before_deg=rounded(np.rad2deg(a[k, ix, :6])),
                          command_deg=rounded(np.rad2deg(b[k, ix, :6])),
                          preceding_mae_deg=rounded(err.mean()), preceding_max_deg=rounded(err.max()),
                          local_max_step_deg=rounded(np.rad2deg(abs(np.diff(b[k, sl, :6], axis=0))).max()))
    return dict(seed=seed, step=start + ix + 1, one_arm_pose=rows)


def measure(net, normalize, folder, seed, start, single=False):
    folder = folder / f"seed-{seed}"
    request = next(c for c in map(json.loads, (folder / "chunks.jsonl").read_bytes().splitlines())
                   if c["start"] == start)
    plan = request["gar"]
    target = next(c for c in plan["goals"] if c["role"] == ("pick" if not start else "place"))
    ix = target["slot"] - 1
    assert target["offset"] == 0 and 0 < ix < 49
    raw, mask, _ = policy.unpack([dict(task="put_object_cabinet", gar=plan)] * len(MODES))
    mask[0] = False
    mask[2, :, 5] = False  # All left-arm goals in this window, including approach.
    known = torch.as_tensor(mask)
    goals = torch.as_tensor(normalize({"actions": raw})["actions"], dtype=torch.float32)
    with np.load(folder / f"input-{start:04d}.npz", allow_pickle=False) as saved:
        def repeat(key):
            return torch.from_numpy(saved[key]).unsqueeze(0).expand(len(MODES), *saved[key].shape).contiguous()
        inputs = dict(main_images=repeat("model_head"), wrist_images=repeat("wrists"),
                      states=repeat("state"), task_descriptions=[request["instruction"]] * len(MODES),
                      extra_view_images=None)
        original = saved["actions"]
    processed = net.precision_processor(net.input_transform(net.obs_processor(inputs), transpose=False))
    obs = Observation.from_dict(processed)
    noise = torch.randn((1, 50, net.config.action_dim),
                        generator=torch.Generator().manual_seed(request["noise_seed"])).repeat(len(MODES), 1, 1)
    if single:
        return self_trial(net, obs, noise, goals, ix, seed, start)
    noise[3, ix, 5] += 1
    a, b, out = sample(net, obs, noise, goals, known)
    assert np.max(abs(b[mask] - raw[mask])) < 1e-6
    if "--place" in sys.argv:
        assert start == 200 and ix == 35 and mask[1].sum() == 6
        return dict(seed=seed, free=b[0].tolist(), guided=b[1].tolist(), unmask_q6=b[2].tolist())
    deg = np.rad2deg
    sl = slice(ix - 1, ix + 2)
    pos = mask[1, :, :6]
    arms = []
    for t in np.flatnonzero(pos[:, 5]):
        arms.append(dict(step=int(start + t + 1), goal_deg=rounded(deg(b[1, t, :6])),
                         before_deg=rounded(deg(a[1, t, :6])),
                         before_error_deg=rounded(deg(a[1, t, :6] - b[1, t, :6]))))
    def path(x):
        return rounded(deg(x[sl, 5]))
    return dict(seed=seed, noise_seed=str(request["noise_seed"]), start=start, step=start + ix + 1,
                role=target["role"], known_arms=arms,
                known_jaw_errors=rounded((a[1] - b[1])[:, 6][mask[1, :, 6]]),
                wrist_deg=dict(free=path(b[0]), guided=path(b[1]), before=path(a[1]),
                               unmask_q6=path(b[2]), archived=path(original)),
                noise_test=dict(chain_delta=rounded((out["chains"][3, :, ix, 5] -
                                                     out["chains"][1, :, ix, 5]).float().numpy()),
                                before_delta_deg=rounded(deg(a[3, ix, 5] - a[1, ix, 5])),
                                after_max_abs=rounded(abs(b[3] - b[1]).max())),
                left_joint_changes_vs_free_deg={
                    name: rounded(deg(b[k, sl, :6] - b[0, sl, :6]))
                    for k, name in [(1, "guided"), (2, "unmask_q6")]},
                before_step_left_mae_vs_free_deg=rounded(deg(abs(
                    (b[1, :ix, :6] - b[0, :ix, :6])[~pos[:ix]])).mean()))


def main(root):
    assert not torch.cuda.is_available()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(137)
    selection = root / "guided-selection"
    spec = next(s for s in json.loads((selection / "candidates.json").read_bytes())
                if s["step"] == 44000 and s["budget"] == 4)
    ckpt = Path(spec["checkpoint"])
    cfg = OmegaConf.load(policy.B / "training/config/sidney_sft_base.yaml").actor.model
    normalize = policy.configure(ckpt)
    net = get_model(cfg)
    gar.install(net)
    load_policy_prompts(net, resolve_policy(ckpt)[1])
    net.to("cpu").requires_grad_(False).eval()
    directory = selection / "rollouts" / spec["label"] / "formal/A"
    with torch.inference_mode():
        single = "--self" in sys.argv
        cases = WINDOWS[:1] if single else (WINDOWS[2:4] if "--place" in sys.argv else WINDOWS)
        for case in cases:
            print(json.dumps(measure(net, normalize, directory, *case, single=single)), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
