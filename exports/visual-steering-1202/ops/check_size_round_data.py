"""Read real feedback samples through the same three-pool OpenPI loader as training."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"

from pathlib import Path
from collections import Counter
import json

from omegaconf import OmegaConf
import torch

from size_pools import DATA, OUTPUT, TASK, PoolWindows, build_loader, episodes, spans


def main():
    root = OUTPUT / "feedback-acceptance"
    views = json.loads((root / "seed-380078" / "accepted-views.json").read_bytes())
    recovered = DATA / "collected-random-review-1206" / f"recovered-{TASK}-100062" / "joint"
    n = episodes(recovered)[0]["length"]
    recovery = dict(root=str(recovered), scene="recovered-100062", offset=0,
                    spans=spans(recovered, 0, n, prefix=479, corrective=True))
    pools = {"raw": [views["raw"]], "marked": [views["marked"]], "recovery": [recovery]}
    manifest = root / "accepted-training-views.json"
    manifest.write_text(json.dumps(pools))
    cfg = OmegaConf.load(max((OUTPUT / "accept-raw/launches").glob("*/resolved.yaml")))
    cfg.data.size_manifest = str(manifest)
    cfg.data.size_guided = True
    cfg.data.num_workers = 0
    cfg.actor.micro_batch_size = 1
    loader, _ = build_loader(cfg, 1, 0)
    sampler = PoolWindows(pools, {}, cfg.actor.seed, 0, 3)
    batches = iter(loader)
    seen = {}
    for i in range(len(pools)):
        key, _, frame, valid = sampler.locate(i)
        observation, action, actual = next(batches)
        assert len(observation.images) == 3 and torch.isfinite(action).all()
        assert action.shape[0] == 1 and action.shape[1] == 50 and int(actual.item()) == valid
        seen[key] = dict(frame=frame, valid_actions=valid, action_shape=list(action.shape),
                         input_cameras=list(observation.images))
    count = Counter(sampler.locate(i)[0] for i in range(96))
    assert set(seen) == set(pools) and all(count[k] == 32 for k in pools)
    report = dict(views=seen, in_three_updates=dict(count))
    (root / "training-read.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
