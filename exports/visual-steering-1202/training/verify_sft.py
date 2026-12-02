"""Small acceptance probe using the same RLinf loader/model as SFT.

Run in the existing server environment. `data` never loads the policy;
`checkpoint` compares saved weights and optionally runs one original SFT loss.
No training, simulator, data conversion, or custom loss is implemented here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def load_config(path: Path, overrides: list[str]):
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(version_base="1.1", config_dir=str(path.parent.resolve())):
        return compose(config_name=path.stem, overrides=overrides)


def make_batch(cfg):
    from rlinf.data.datasets.openpi_rlinf import build_official_openpi_sft_dataloader

    loader, data_cfg = build_official_openpi_sft_dataloader(
        cfg, world_size=1, rank=0, data_paths=cfg.data.train_data_paths
    )
    batch = next(iter(loader))
    return batch, data_cfg


def batch_report(batch, data_cfg):
    import numpy as np
    import torch

    observation, actions = batch if isinstance(batch, tuple) else (batch["observation"], batch["actions"])
    action_array = actions.detach().cpu().numpy() if torch.is_tensor(actions) else np.asarray(actions)
    state = observation.state
    state_array = state.detach().cpu().numpy() if torch.is_tensor(state) else np.asarray(state)
    assert action_array.shape[-2:] == (50, 32), action_array.shape
    assert state_array.shape[-1] == 32, state_array.shape
    assert np.isfinite(action_array).all() and np.isfinite(state_array).all()
    assert len(observation.images) == 3
    assert data_cfg.use_quantile_norm is False
    return {
        "actions_shape": list(action_array.shape),
        "state_shape": list(state_array.shape),
        "images": {name: list(value.shape) for name, value in observation.images.items()},
        "use_quantile_norm": data_cfg.use_quantile_norm,
        "asset_id": data_cfg.asset_id,
        "finite_batch": True,
    }


def group_name(name: str) -> str:
    if "vision_tower" in name or "vision_model" in name:
        return "vision"
    if "gemma_expert" in name:
        return "action_expert"
    if "paligemma" in name:
        return "language_and_connector"
    return "action_projections_and_other"


def trainable_report(model):
    out = {}
    for name, param in model.named_parameters():
        key = f"{group_name(name)}/{param.dtype}"
        row = out.setdefault(key, {"parameters": 0, "trainable": 0})
        row["parameters"] += param.numel()
        row["trainable"] += param.numel() if param.requires_grad else 0
    return out


def checkpoint_report(path: Path, base: Path):
    import torch
    from safetensors import safe_open

    candidates = [path / "actor/model_state_dict/full_weights.pt", path / "model_state_dict/full_weights.pt"]
    weights_path = next((candidate for candidate in candidates if candidate.is_file()), None)
    if weights_path is None:
        raise FileNotFoundError(f"No saved full_weights.pt under {path}")
    weights = torch.load(weights_path, map_location="cpu", mmap=True, weights_only=True)
    probes = {}
    source_keys = set()
    for source in sorted(base.glob("*.safetensors")):
        with safe_open(source, framework="pt", device="cpu") as reader:
            for name in reader.keys():
                source_keys.add(name)
                assert name in weights, f"Missing saved parameter: {name}"
                current = weights[name]
                source_slice = reader.get_slice(name)
                assert list(current.shape) == source_slice.get_shape(), name
                group = group_name(name)
                row = probes.setdefault(group, {"tensors_probed": 0, "values_changed": 0, "max_abs_delta": 0.0})
                # Several tensors per module family; report this explicitly as a probe.
                if row["tensors_probed"] >= 4 or not current.is_floating_point() or current.numel() == 0:
                    continue
                original = reader.get_tensor(name).reshape(-1)
                flat = current.reshape(-1)
                stride = max(1, flat.numel() // 65536)
                before, after = original[::stride].float(), flat[::stride].float()
                assert torch.isfinite(after).all(), name
                delta = (after - before).abs()
                row["tensors_probed"] += 1
                row["values_changed"] += int(torch.count_nonzero(delta))
                row["max_abs_delta"] = max(row["max_abs_delta"], float(delta.max()))
    assert source_keys, f"No base safetensors in {base}"
    unexpected = sorted(set(weights) - source_keys)
    assert not unexpected, f"Unexpected saved keys: {unexpected[:10]}"
    changed = sum(row["values_changed"] for row in probes.values())
    assert changed > 0, "No difference from base observed in module probes"
    return {
        "full_weights": str(weights_path),
        "weight_keys": len(weights),
        "matching_base_keys_and_shapes": True,
        "module_delta_probes": probes,
        "weight_difference_from_base_observed": changed > 0,
        "base_difference_includes_initialization_cast": True,
        "training_state_files": [str(item.relative_to(path)) for item in path.rglob("checkpoint_rank_*.pt")],
    }


def exact_reload_report(model, weights_path: str):
    import torch

    saved = torch.load(weights_path, map_location="cpu", mmap=True, weights_only=True)
    loaded = model.state_dict()
    assert set(loaded) == set(saved), "Reloaded state_dict keys differ from saved full weights"
    for name, expected in saved.items():
        actual = loaded[name].detach().cpu()
        assert actual.dtype == expected.dtype, (name, actual.dtype, expected.dtype)
        assert actual.shape == expected.shape, name
        assert torch.equal(actual, expected), f"Reload changed saved tensor: {name}"
    return {"exact_reload_from_full_weights": True, "exact_reload_tensor_count": len(saved)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mode", choices=["data", "model", "checkpoint"], required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--forward", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    assert cfg.actor.model.openpi.config_name == "pi05_sidney_robotwin"
    assert cfg.actor.model.openpi.train_expert_only is False
    assert cfg.actor.model.openpi_data.adapt_to_pi is False
    assert cfg.actor.model.openpi_data.extra_delta_transform is False
    assert cfg.actor.global_batch_size == 16
    stats = Path(cfg.actor.model.openpi_data.norm_stats_path)
    result = {"mode": args.mode, "dataset": str(cfg.data.train_data_paths), "stats_sha256": hashlib.sha256(stats.read_bytes()).hexdigest()}
    import importlib.metadata
    import inspect
    import openpi.training.data_loader as dependency_loader
    from rlinf.data.datasets.openpi_rlinf.official_sft_data_loader import build_official_openpi_sft_dataloader
    result["loader_source"] = inspect.getfile(build_official_openpi_sft_dataloader)
    result["openpi_loader_source"] = inspect.getfile(dependency_loader)
    try:
        result["lerobot_version"] = importlib.metadata.version("lerobot")
    except importlib.metadata.PackageNotFoundError:
        result["lerobot_version"] = "source checkout without distribution metadata"
    if args.mode == "data":
        batch, data_cfg = make_batch(cfg)
        result.update(batch_report(batch, data_cfg))
    else:
        base = Path(cfg.actor.model.model_path)
        if args.mode == "checkpoint":
            if args.checkpoint is None:
                parser.error("--checkpoint is required for checkpoint mode")
            result.update(checkpoint_report(args.checkpoint, base))
            cfg.actor.model.model_path = str(args.checkpoint)
        from rlinf.models.embodiment.openpi import get_model

        model = get_model(cfg.actor.model)
        result["parameter_modules"] = trainable_report(model)
        result["loaded_model_path"] = str(cfg.actor.model.model_path)
        if args.mode == "checkpoint":
            result.update(exact_reload_report(model, result["full_weights"]))
        if args.forward:
            import torch
            from rlinf.models.embodiment.base_policy import ForwardType

            model = model.to(args.device)
            batch, data_cfg = make_batch(cfg)
            result.update(batch_report(batch, data_cfg))
            torch.manual_seed(1000)
            with torch.no_grad():
                value = model(forward_type=ForwardType.SFT, data=batch)
            loss = value if torch.is_tensor(value) else value["loss"]
            assert torch.isfinite(loss).all(), loss
            result["reloaded_original_sft_loss"] = float(loss)
    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
