"""Apply narrow SFT fixes to the task's isolated RLinf runtime.

Source anchors are from training/upstream, fetched from SZ1 on 2026-12-02.
The caller owns runtime selection; this script never touches a queue or GPU.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def replace_once(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    if new in text:
        print(f"already applied: {path}")
        return
    if text.count(old) != 1:
        raise ValueError(f"Source anchor mismatch in {path}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print(f"patched: {path}")


def replace_known_block(path: Path, versions: tuple[str, ...], final: str) -> None:
    """Replace the longest known whole block, or keep the final block intact."""
    text = path.read_text(encoding="utf-8")
    if final in text:
        print(f"already applied: {path}")
        return
    for previous in sorted(versions, key=len, reverse=True):
        if previous in text:
            if text.count(previous) != 1:
                raise ValueError(f"Ambiguous factory source in {path}")
            path.write_text(text.replace(previous, final, 1), encoding="utf-8")
            print(f"patched: {path}")
            return
    raise ValueError(f"Factory source anchor mismatch in {path}")


def patch_openpi_factory(path: Path) -> None:
    """Apply the final factory once, accepting the known deployed revisions."""
    replace_once(path,
        '''def get_model(cfg: DictConfig, torch_dtype=None):
''',
        '''def _sft_projection_output_fp32(module, args, output):
    # PI0Pytorch's FM target is FP32. FSDP makes the projection BF16;
    # promote only its output so the existing MSE has matching FP32 operands.
    return output.float()


def get_model(cfg: DictConfig, torch_dtype=None):
''')
    original_preload = '''    # train expert only
'''
    fp32_preload = '''    # Preserve FP32 training checkpoints before load_state_dict can
    # copy them into constructor-created BF16 parameter storage.
    preserve_sft_full_weights = bool(cfg.get("sft_fp32_master", False)) and (
        os.path.exists(full_weights_path) or os.path.exists(actor_full_weights_path)
    )
    if preserve_sft_full_weights:
        model.float()
    # train expert only
'''
    final_preload = fp32_preload.replace(original_preload, '''    # FSDP full checkpoints store embedding/head as distinct tensors.
    # Restore both keys without a tied lm_head overwriting learned embeddings.
    if os.path.exists(full_weights_path) or os.path.exists(actor_full_weights_path):
        paligemma = model.paligemma_with_expert.paligemma
        embedding = paligemma.get_input_embeddings()
        head = paligemma.get_output_embeddings()
        if head.weight is embedding.weight:
            head.weight = torch.nn.Parameter(
                head.weight.detach().clone(), requires_grad=head.weight.requires_grad
            )
''' + original_preload)
    replace_known_block(path, (fp32_preload, original_preload), final_preload)
    original = '''    model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
'''
    master = original + '''    # Task-scoped SFT option: FSDP casts compute to BF16 while AdamW keeps
    # FP32 parameters/state, so small warmup updates remain representable.
    if cfg.get("sft_fp32_master", False):
        model.float()
'''
    with_hook = master + '''        model.action_out_proj.register_forward_hook(_sft_projection_output_fp32)
'''
    final = '''    # Keep the accepted base initialization and ordinary inference cast.
    # A full SFT checkpoint has already been loaded into FP32 storage above.
    if not preserve_sft_full_weights:
        model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
    if cfg.get("sft_fp32_master", False):
        model.float()
        model.action_out_proj.register_forward_hook(_sft_projection_output_fp32)
'''
    replace_known_block(path, (with_hook, master, original), final)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    args = parser.parse_args()
    root = args.runtime.resolve()
    if not (root / "examples/sft/train_vla_sft.py").is_file():
        raise ValueError(f"Not an RLinf runtime: {root}")
    path = root / "rlinf/data/datasets/openpi_rlinf/official_sft_data_loader.py"
    replace_once(path,
        '''    if model_type == SupportedModel.OPENPI_RLINF:
        config = dataclasses.replace(
            config,
            num_workers=int(
                OmegaConf.select(cfg, "data.num_workers", default=config.num_workers)
            ),
            seed=int(OmegaConf.select(cfg, "actor.seed", default=config.seed)),
        )
        _validate_openpi_rlinf_model_shape(model_cfg, config)
''',
        '''    # Both legacy OPENPI and OPENPI_RLINF use this same SFT loader.
    config = dataclasses.replace(
        config,
        num_workers=int(
            OmegaConf.select(cfg, "data.num_workers", default=config.num_workers)
        ),
        seed=int(OmegaConf.select(cfg, "actor.seed", default=config.seed)),
    )
    if model_type == SupportedModel.OPENPI_RLINF:
        _validate_openpi_rlinf_model_shape(model_cfg, config)
''')
    path = root / "rlinf/models/embodiment/openpi/__init__.py"
    patch_openpi_factory(path)
    path = root / "rlinf/workers/sft/fsdp_vla_sft_worker.py"
    replace_once(path,
        '''    def get_eval_model_output(self, batch: dict[str, Any]):
''',
        '''    def run_training(self):
        if not self.cfg.runner.get("verify_sft_update", False):
            return super().run_training()
        # Acceptance only: sample local FSDP parameter shards immediately
        # around the real training step (after optimizer initialization).
        probes = []
        for name, param in self.model.named_parameters():
            if param.requires_grad and param.numel():
                probes.append((name, param, param.detach().reshape(-1)[:256].float().clone()))
        metrics = super().run_training()
        groups = {"vision": 0.0, "language": 0.0, "expert": 0.0, "other": 0.0}
        for name, param, before in probes:
            if "vision" in name:
                group = "vision"
            elif "gemma_expert" in name:
                group = "expert"
            elif "paligemma" in name:
                group = "language"
            else:
                group = "other"
            delta = (param.detach().reshape(-1)[:256].float() - before).abs()
            groups[group] = max(groups[group], float(delta.max()))
        metrics.update({f"update_probe_{key}_max": value for key, value in groups.items()})
        if not any(value > 0 for value in groups.values()):
            raise RuntimeError("SFT acceptance: no real parameter update observed")
        return metrics

    def get_eval_model_output(self, batch: dict[str, Any]):
''')
    path = root / "rlinf/hybrid_engines/fsdp/strategy/fsdp.py"
    replace_once(path,
        '''        mixed_precision = MixedPrecision(
            param_dtype=param_dtype,
            reduce_dtype=reduce_dtype,
            buffer_dtype=buffer_dtype,
        )
''',
        '''        mixed_precision = MixedPrecision(
            param_dtype=param_dtype,
            reduce_dtype=reduce_dtype,
            buffer_dtype=buffer_dtype,
            cast_forward_inputs=self.cfg.fsdp_config.get("cast_forward_inputs", False),
        )
''')
    path = root / "rlinf/models/embodiment/openpi/openpi_action_model.py"
    replace_once(path,
        '''    def sft_forward(self, data, use_action_chunk_loss: bool = False, **kwargs):
''',
        '''    def _preprocess_observation(self, observation, *, train=True):
        # Sidney's published recipe disables image augmentation. The inherited
        # OpenPI SFT forward otherwise enables crop/rotation/color changes.
        augment = bool(getattr(self.config, "sft_image_augmentation", True))
        return super()._preprocess_observation(observation, train=train and augment)

    def sft_forward(self, data, use_action_chunk_loss: bool = False, **kwargs):
''')
    path = root / "rlinf/hybrid_engines/fsdp/utils.py"
    replace_once(path,
        '''    elif lr_scheduler == "cosine":
''',
        '''    elif lr_scheduler == "lerobot_cosine_decay_with_warmup":
        # Sidney's saved scheduler.type is cosine_decay_with_warmup.
        # Match LeRobot CosineDecayWithWarmupSchedulerConfig: after warmup,
        # cosine uses absolute step/decay_steps and stays at the final LR.
        from torch.optim.lr_scheduler import LambdaLR

        peak_lr = optimizer.param_groups[0]["lr"]
        alpha = min_lr_rate if min_lr_rate is not None else min_lr / peak_lr

        def lr_lambda(current_step):
            if current_step < num_warmup_steps:
                return (current_step + 1) / (num_warmup_steps + 1)
            step = min(current_step, num_training_steps)
            cosine = 0.5 * (1 + math.cos(math.pi * step / num_training_steps))
            return (1 - alpha) * cosine + alpha

        return LambdaLR(optimizer, lr_lambda, last_epoch=last_epoch)
    elif lr_scheduler == "cosine":
''')


if __name__ == "__main__":
    main()
