"""44k first-window wrist controls. Run with EVAL_ROOT, or add --replay BLOCKS.jsonl."""
import json
import os
from pathlib import Path
import sys

import numpy as np


SEEDS = (553, 514, 1519, 1176, 889, 859, 679, 1008, 281, 1258, 61, 563)
MODES = ("guided", "unmask", "self_wrist")


def specification(root):
    s = root / "guided-selection"
    spec = next(r for r in json.loads((s / "candidates.json").read_bytes())
                if (r["step"], r["budget"]) == (44000, 4))
    return s / "rollouts" / spec["label"] / "formal/A", Path(spec["checkpoint"])


def predict(net, norm, directory, seed):
    from raw137 import torch, policy, Observation, sample
    f = directory / f"seed-{seed}"
    req = json.loads((f / "chunks.jsonl").read_bytes().splitlines()[0])
    assert req["start"] == 0
    raw, mask, _ = policy.unpack([dict(task="put_object_cabinet", gar=req["gar"])] * 4)
    wrist = np.flatnonzero(mask[1, :, 5])
    assert wrist.tolist() == [30, 48] and mask[1].sum() == 13
    mask[0] = False
    mask[2, :, 5] = False
    goals = torch.tensor(norm({"actions": raw})["actions"], dtype=torch.float32)
    with np.load(f / "input-0000.npz") as z:
        def repeat(key):
            x = torch.tensor(z[key])
            return x.unsqueeze(0).repeat(4, *([1] * x.ndim))
        inp = dict(main_images=repeat("model_head"), wrist_images=repeat("wrists"),
                   states=repeat("state"), task_descriptions=[req["instruction"]] * 4,
                   extra_view_images=None)
    obs = Observation.from_dict(net.precision_processor(net.input_transform(net.obs_processor(inp), transpose=False)))
    noise = torch.randn((1, 50, net.config.action_dim),
                        generator=torch.Generator().manual_seed(req["noise_seed"])).repeat(4, 1, 1)
    _, free, autonomous = sample(net, obs, noise, goals, torch.zeros_like(goals, dtype=torch.bool))
    goals[3, wrist, 5] = autonomous["actions"][0, wrist, 5]
    _, a, _ = sample(net, obs, noise, goals, torch.tensor(mask))
    assert np.array_equal(a[0], free[0]) and np.array_equal(a[3, wrist, 5], free[0, wrist, 5])
    unchanged = mask.copy()
    unchanged[3, :, 5] = False
    assert abs(a[unchanged] - raw[unchanged]).max() < 1e-6
    return dict(seed=seed, noise_seed=str(req["noise_seed"]),
                free_q6_deg=np.degrees(free[0, wrist, 5]).round(4).tolist(),
                **{k: a[i].tolist() for i, k in enumerate(MODES, 1)})


def probe(root):
    from raw137 import torch, policy, gar, get_model, load_policy_prompts, resolve_policy, OmegaConf
    assert not torch.cuda.is_available()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(137)
    directory, ck = specification(root)
    norm = policy.configure(ck)
    cfg = OmegaConf.load(policy.B / "training/config/sidney_sft_base.yaml").actor.model
    net = get_model(cfg)
    gar.install(net)
    load_policy_prompts(net, resolve_policy(ck)[1])
    net.to("cpu").requires_grad_(False).eval()
    with torch.inference_mode():
        for seed in SEEDS:
            print(json.dumps(predict(net, norm, directory, seed)), flush=True)


def replay(root, rows):
    import contextlib
    import gc
    import io
    from cabinet_preview75 import api

    assert not os.environ.get("CUDA_VISIBLE_DEVICES") and len(os.sched_getaffinity(0)) == 1
    sim = api()
    directory, _ = specification(root)

    def simulate(cmd):
        ep = sim["restore"](seed)
        task = ep.task
        touched = sim["touched"](task, [task.object, task.cabinet])
        assert np.max(abs(sim["points"](task) - initial)) < 1e-5
        positions, both = [], []
        for a in cmd:
            task.take_action(a.copy(), action_type="qpos")
            positions.append(sim["points"](task)[0].copy())
            both.append(touched()[0, 0] == 3)
        delta = (np.asarray(positions) - initial[0]) * 1000
        xy = np.linalg.norm(delta[:, :2], axis=-1)
        if "--cross" in sys.argv:
            moved = np.flatnonzero(xy > 2)
            return dict(first_2mm=int(moved[0] + 1) if len(moved) else None,
                        first_contact=int(np.argmax(both) + 1) if any(both) else None,
                        peak_mm=round(float(xy.max()), 3), xy_41_50_mm=xy[40:50].round(3).tolist(),
                        xyz_at_peak_mm=delta[xy.argmax()].round(3).tolist())
        wrist = np.degrees(cmd[:, 5])
        return dict(wrist_deg=wrist[[30, 47, 48, 49, 50]].round(3).tolist(),
                    wrist_jump_deg=round(float(abs(np.diff(wrist[:50])).max()), 3),
                    left_jump_deg=round(float(np.degrees(abs(np.diff(cmd[:50, :6], axis=0))).max()), 3),
                    transition_deg=round(float(abs(wrist[49] - wrist[50])), 3),
                    xy_mm=xy[[47, 48, 49, 99]].round(3).tolist(),
                    max_xy50_mm=round(float(xy[:50].max()), 3),
                    max_xy100_mm=round(float(xy.max()), 3),
                    contact_81_100=int(sum(both[80:100])))

    for row in rows:
        seed = row["seed"]
        if "--cross" in sys.argv and seed != 1258:
            continue
        f = directory / f"seed-{seed}"
        initial = np.array(json.loads((f / "initial.json").read_bytes())["xyz"])
        if "--cross" in sys.argv:
            result = dict(seed=seed)
            for name, donor in (("unmask", "self_wrist"), ("self_wrist", "unmask")):
                for swap in (False, True):
                    cmd = np.array(row[name])
                    if swap:
                        cmd[:, 5] = np.array(row[donor])[:, 5]
                    with contextlib.redirect_stdout(io.StringIO()):
                        result[name + ("_swap" if swap else "")] = simulate(cmd)
                    gc.collect()
            print("WRIST138" + json.dumps(result), flush=True)
            continue
        with np.load(f / "input-0050.npz") as z:
            tail = z["actions"]
        with np.load(f / "scorer.npz") as z:
            xy = np.linalg.norm(z["step_xyz_tcp_grip_qpos"][:50, 1:3] - initial[0, :2], axis=1)
        result = dict(seed=seed, noise_seed=row["noise_seed"], free_q6_deg=row["free_q6_deg"],
                      saved_max_xy50_mm=round(float(xy.max() * 1000), 3),
                      saved_success=bool(json.loads((f / "result.json").read_bytes())["native_success"]))
        for mode in MODES:
            cmd = np.vstack([np.asarray(row[mode]), tail])
            assert cmd.shape == (100, 14) and np.isfinite(cmd).all()
            with contextlib.redirect_stdout(io.StringIO()):
                result[mode] = simulate(cmd)
            gc.collect()
        print("WRIST138" + json.dumps(result), flush=True)


if __name__ == "__main__":
    if "--replay" in sys.argv:
        tape = Path(sys.argv[sys.argv.index("--replay") + 1])
        replay(Path(sys.argv[1]), [json.loads(line) for line in tape.read_bytes().splitlines()
                                   if line.startswith(b'{"seed":')])
        os._exit(0)
    probe(Path(sys.argv[1]))
