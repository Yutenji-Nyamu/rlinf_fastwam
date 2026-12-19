"""Offline GAR action completion on the 50 official training demonstrations.

The expert's later actions supply sparse labels and a fixed comparison target.
This process never sends them to a simulator or the closed-loop evaluator.
"""
import argparse
import io
import json
import os
from pathlib import Path
import sys

os.environ["TORCH_COMPILE_DISABLE"] = os.environ["TORCHDYNAMO_DISABLE"] = "1"
B = Path(__file__).resolve().parents[1]
GAR = B / "rlinf/docs/rpent_robotwin_pi05/visual_steering_20261202/gar"
sys.path[:0] = [str(GAR), str(B / "training"), str(B / "rlinf")]

import numpy as np
from label114 import draw_mask, identify

POOLS = B / "size-ranking-1207/cabinet-priority/regrasp-v1/clean-pools.json"
BUDGETS = np.arange(5)


def window(events, episode):
    # Position the contact pose at action 24, leaving space for the entire close.
    phase = "pick" if episode % 2 else "align"
    start = events[phase][1] - 24
    masks = draw_mask(events, np.full(5, start), BUDGETS)
    if (start < 0 or (masks[:-1] & ~masks[1:]).any() or
            masks.sum((1, 2)).tolist() != [0, 6, 7, 13, 14]):
        raise ValueError(f"Expected nested contact goals in episode {episode}")
    return phase, start, masks


def example(root, tasks, episode):
    import pyarrow.parquet as pq
    from PIL import Image
    import torch

    table = pq.read_table(root / f"data/chunk-000/episode_{episode:06d}.parquet", use_threads=False)
    actions = np.array(table["action"].to_pylist(), np.float32)
    initial = np.array(table["observation.state"][0].as_py(), np.float32)
    phase, start, masks = window(identify(np.vstack([initial, actions])), episode)

    def photo(camera):
        row = table["observation.images.cam_" + camera][start].as_py()
        with Image.open(io.BytesIO(row["bytes"]) if row.get("bytes") else root / row["path"]) as img:
            return torch.from_numpy(np.array(img.convert("RGB")))

    state = torch.tensor(table["observation.state"][start].as_py(), dtype=torch.float32)
    text = tasks[table["task_index"][start].as_py()]
    batch = dict(main_images=photo("high")[None],
                 wrist_images=torch.stack([photo("left_wrist"), photo("right_wrist")])[None],
                 states=state[None], task_descriptions=[text], extra_view_images=None)
    return phase, start, batch, actions[None, start:start + 50], masks


def score(net, normalizer, sample, episode, device):
    import torch
    from torch.utils._pytree import tree_map
    from openpi.models.model import Observation
    import bridge116 as gar

    phase, start, batch, targets, masks = sample
    inputs = net.precision_processor(net.input_transform(net.obs_processor(batch), transpose=False))
    obs = Observation.from_dict(tree_map(lambda t: t.expand(5, *t.shape[1:]).contiguous()
                                         if torch.is_tensor(t) else t, inputs))
    values = normalizer({"actions": targets})["actions"]
    known = torch.as_tensor(masks, device=device)
    goals = torch.as_tensor(values, dtype=torch.float32, device=device).expand_as(known)
    goals = goals.masked_fill(~known, float("nan"))
    noise = torch.randn((1, 50, net.config.action_dim),
                        generator=torch.Generator().manual_seed(117000 + episode))
    noise = noise.to(device).expand(5, -1, -1).contiguous()
    def predict(model):
        # Match live_bridge116 and the RLinf evaluation time grid exactly.
        return model.sample_actions(obs, noise=noise, mode="eval", compute_values=False)["actions"]

    seen = []
    with net.action_in_proj.register_forward_pre_hook(lambda _, args: seen.append(args[0])):
        out = gar.impose(gar._call(net, goals, known, predict), goals, known)
    if len(seen) != 10 or any(not torch.equal(v[..., :14][known], goals[known]) for v in [*seen, out]):
        raise ValueError(f"Known action changed during denoising in episode {episode}")
    decoded = net.output_transform({"actions": out, "state": obs.state})["actions"].detach().cpu().numpy()
    errors = np.abs(decoded - targets)
    worst = float(errors[masks].max())
    if not np.isfinite(errors).all() or worst > 1e-6:
        raise ValueError(f"Invalid decoded target in episode {episode}: {worst}")
    # Compare exactly the same 686 unknown scalars at all five budgets.
    unknown = ~masks[-1]

    def mae(columns, scale=1.0):
        data = errors[:, :, columns][:, unknown[:, columns]]
        return (data.mean(axis=1) * scale).tolist()

    return dict(episode=episode, phase=phase, window_1based=[start + 1, start + 50],
                known_max_abs=worst, arm_mae_deg=mae([*range(6), *range(7, 13)], 180 / np.pi),
                active_arm_mae_deg=mae(slice(0, 6) if phase == "pick" else slice(7, 13), 180 / np.pi),
                jaw_mae=mae([6, 13]), active_jaw_mae=mae([6] if phase == "pick" else [13]))


def measure(checkpoint, root, device):
    import torch
    from omegaconf import OmegaConf
    from openpi import transforms
    from openpi.shared import normalize
    from rlinf.models.embodiment.openpi import get_model
    from size_prompts import load_policy_prompts, resolve_policy
    from bridge116 import install

    cfg = OmegaConf.load(B / "training/config/sidney_sft_base.yaml").actor.model
    base, weights = resolve_policy(checkpoint)
    meta = json.loads((checkpoint / "size_policy.json").read_bytes())
    if (base != Path(cfg.model_path) or not meta.get("gar_guided") or meta["kind"] != "full" or
            cfg.openpi_data.extra_delta_transform or cfg.openpi_data.use_quantile_norm):
        raise ValueError("Expected a guided Sidney GAR checkpoint and original action normalization")
    net = get_model(cfg)
    install(net)
    load_policy_prompts(net, weights)  # strict load, including the trained GAR projection
    net.to(device).eval()
    normalizer = transforms.Normalize(normalize.load(Path(cfg.openpi_data.norm_stats_path).parent),
                                      use_quantiles=False)
    tasks = {r["task_index"]: r["task"] for r in
             map(json.loads, (root / "meta/tasks.jsonl").read_bytes().splitlines())}
    with torch.no_grad():
        rows = [score(net, normalizer, example(root, tasks, i), i, device) for i in range(50)]
    means = {}
    for phase in ("pick", "align", "all"):
        cases = [r for r in rows if phase in (r["phase"], "all")]
        means[phase] = {k: np.mean([r[k] for r in cases], axis=0).tolist() for k in
                        ("arm_mae_deg", "active_arm_mae_deg", "jaw_mae", "active_jaw_mae")}
    return dict(protocol="offline-train-demo-completion", checkpoint=str(checkpoint), step=meta["step"],
                episodes=50, steps=10, seed_base=117000, budgets=BUDGETS.tolist(),
                known_cells=[0, 6, 7, 13, 14], common_unknown=686, known_violations=0,
                known_max_abs=max(r["known_max_abs"] for r in rows), means=means, examples=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    root = args.root or Path(json.loads(POOLS.read_bytes())["raw"][0]["root"])
    result = measure(args.checkpoint, root, args.device)
    from size_experiment_queue import save
    save(args.output, result)
    print(json.dumps(result["means"]), flush=True)
