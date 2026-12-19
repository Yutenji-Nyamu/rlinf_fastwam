"""Read-only H50/M10 check with the actual base policy on official episode 0."""
import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TORCHDYNAMO_DISABLE"] = "1"
import io
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq
import torch
from omegaconf import OmegaConf
from PIL import Image

import bridge116 as gar
from label114 import draw_mask, identify
from openpi.models.model import Observation
from openpi import transforms
from openpi.shared import normalize


def measure(root, deployment):
    assert not torch.cuda.is_available()
    torch.set_num_threads(4)
    sys.path.insert(0, str(deployment / "rlinf"))
    from rlinf.models.embodiment.openpi import get_model

    cfg = OmegaConf.load(deployment / "training/config/sidney_sft_base.yaml").actor.model
    assert cfg.openpi.config_name == "pi05_sidney_robotwin" and not cfg.openpi_data.extra_delta_transform
    table = pq.read_table(root / "data/chunk-000/episode_000000.parquet", use_threads=False)
    start = 100

    def photo(camera):
        row = table["observation.images.cam_" + camera][start].as_py()
        img = Image.open(io.BytesIO(row["bytes"]) if row.get("bytes") else root / row["path"])
        return torch.from_numpy(np.array(img.convert("RGB")))

    task_id = table["task_index"][start].as_py()
    tasks = [json.loads(row) for row in (root / "meta/tasks.jsonl").read_text().splitlines()]
    task = next(item["task"] for item in tasks if item["task_index"] == task_id)
    state = torch.tensor(table["observation.state"][start].as_py(), dtype=torch.float32)
    batch = dict(main_images=photo("high")[None],
                 wrist_images=torch.stack([photo("left_wrist"), photo("right_wrist")])[None],
                 states=state[None], task_descriptions=[task], extra_view_images=None)
    actions = np.array(table["action"].to_pylist(), np.float32)
    initial = np.array(table["observation.state"][0].as_py(), np.float32)
    events = identify(np.vstack([initial, actions]))
    known = torch.from_numpy(draw_mask(events, np.array([start]), 2))
    stats = normalize.load(Path(cfg.openpi_data.norm_stats_path).parent)
    targets = actions[None, start:start + 50]
    values = transforms.Normalize(stats, use_quantiles=False)({"actions": targets})["actions"]
    goals = torch.tensor(values, dtype=torch.float32).masked_fill(~known, float("nan"))
    net = get_model(cfg).to("cpu").eval()
    obs = Observation.from_dict(net.precision_processor(net.input_transform(net.obs_processor(batch), transpose=False)))
    torch.manual_seed(116)
    z = torch.randn((1, 50, 32))

    def call():
        return net.sample_actions(obs, noise=z.clone(), mode="eval", compute_values=False)["actions"]

    with torch.no_grad():
        ref = call()
        gar.install(net)
        free = gar._call(net, goals, torch.zeros_like(known), lambda model: call())
        assert torch.equal(ref, free)
        seen = []
        h = net.action_in_proj.register_forward_pre_hook(lambda m, args: seen.append(args[0].clone()))
        guided = gar.impose(gar._call(net, goals, known, lambda model: call()), goals, known)
        h.remove()
        assert len(seen) == 10 and guided.isfinite().all()
        assert all(torch.equal(x[..., :14][known], goals[known]) for x in [*seen, guided])
        decoded = net.output_transform({"actions": guided, "state": obs.state})["actions"]
        raw_error = (decoded[known] - torch.as_tensor(targets)[known]).abs().max().item()
        assert raw_error < 1e-6
    return dict(base=Path(cfg.model_path).name, device="cpu", episode=0, window=[101, 150],
                batch=1, cameras=3, policy="RLinf OpenPI eval", steps=len(seen),
                known_cells=int(known.sum()), known_violations=0, max_raw_target_error=raw_error,
                zero_guide_max_abs_delta=(free-ref).abs().max().item(),
                marker_parameter_count=net.gar_mask_proj.weight.numel(),
                trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad))


if __name__ == "__main__":
    print(json.dumps(measure(Path(sys.argv[1]), Path(sys.argv[2]))))
