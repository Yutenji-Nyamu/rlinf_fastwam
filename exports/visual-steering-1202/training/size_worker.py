"""Extend the existing Sidney / RLinf FSDP worker only for the new data and prompts."""
import json
import os
import time
from pathlib import Path
from types import MethodType

import torch
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.utils._pytree import tree_map
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from rlinf.utils.pytree import register_pytree_dataclasses
from rlinf.utils.utils import get_rng_state, set_rng_state
from rlinf.workers.sft.fsdp_vla_sft_worker import FSDPVlaSftWorker

from size_activation_policy import retain_joint_layers
from size_pools import build_loader
from size_prompts import portable_weights, train_prompt
from size_prompt32_runtime import record_oom


def phase_loss(model, data, **kwargs):
    # Same per-action flow-matching MSE as RLinf. A phase may end in the
    # middle of H50. Average each sample over only that command's timesteps.
    obs, actions, lengths = data
    device = next(model.parameters()).device
    register_pytree_dataclasses(obs)
    obs = tree_map(lambda x: torch.as_tensor(x, device=device) if x is not None else None, obs)
    actions = actions.to(device=device, dtype=torch.float32)
    lengths = lengths.to(device)
    # Out-of-phase clean actions must not be visible to denoising neighbors.
    # Replicate the last valid action, as in LeRobot episode-end padding.
    idx = torch.arange(actions.size(1), device=device)[None, :]
    lookup = torch.minimum(idx, lengths[:, None] - 1).long()
    actions = actions.gather(1, lookup[..., None].expand_as(actions))
    losses = PI0Pytorch.forward(model, obs, actions)
    mask = idx < lengths[:, None]
    return ((losses.mean(dim=-1) * mask).sum(dim=1) / lengths).mean()


def save_atomic(value, path):
    tmp = path.with_suffix(".partial")
    torch.save(value, tmp)
    os.replace(tmp, path)


class SizeWorker(FSDPVlaSftWorker):
    @record_oom("train")
    def run_training(self):
        if self.global_step==self.cfg.actor.get("size_profile_update",-1):
            from size_step_profile import trace_live_update
            return trace_live_update(self, self._run_size_training)
        return self._run_size_training()

    def _run_size_training(self):
        mode = self.cfg.actor.get("size_slot2_attention_mode")
        if mode:
            from size_slot2_attention_trial import attention_mode
            with attention_mode(mode):
                return self._run_size_microbatches()
        return self._run_size_microbatches()

    def _run_size_microbatches(self):
        if self.cfg.actor.get("size_prefetch_frames", False):
            from size_input_staging import StagedBatches
            cache = self.frame_features
            if cache.shared is not None and not cache.disabled and not isinstance(self.data_iter, StagedBatches):
                self.data_iter = StagedBatches(self.data_iter, cache)
        if self.gradient_accumulation == 1 or not self.cfg.actor.get("size_paired_flow_draws", False):
            return super().run_training()
        from size_batch32_policy import paired_flow_draws
        with paired_flow_draws(self.model.module, self.micro_batch_size, self.gradient_accumulation):
            return super().run_training()

    def build_optimizer(self, model, enable_critic_warmup=False):
        if self.cfg.actor.get("size_prompt_recipe") == "cspd-muon":
            from size_prompt_optim import ShardedPromptMuon
            pair = model.module.size_prompts["task"]
            return ShardedPromptMuon(pair.vision, pair.action, self.cfg.actor.prompt_length,
                                     self.cfg.actor.optim.lr, model.process_group)
        return super().build_optimizer(model, enable_critic_warmup)

    def build_lr_scheduler(self, optimizer, optim_config, last_epoch=-1):
        if optim_config.get("lr_scheduler") == "cspd_cosine":
            from size_prompt_optim import cspd_scheduler
            return cspd_scheduler(optimizer, optim_config.total_training_steps,
                                  optim_config.min_lr / optim_config.lr, last_epoch)
        return super().build_lr_scheduler(optimizer, optim_config, last_epoch)

    def model_provider_func(self):
        model = super().model_provider_func()
        share_angles = self.cfg.actor.get("size_share_joint_angles", False)
        skip_prefix = self.cfg.actor.get("size_action_loss_only", False)
        if share_angles or self.cfg.actor.get("size_reuse_residual", False) or skip_prefix:
            from upstream.openpi.models_pytorch.gemma_pytorch import PaliGemmaWithExpertModel
            tower = model.paligemma_with_expert
            tower.forward = MethodType(PaliGemmaWithExpertModel.forward, tower)
            tower.size_reuse_residual = self.cfg.actor.get("size_reuse_residual", False)
            tower.size_share_joint_angles = share_angles
            tower.size_action_loss_only = skip_prefix
            tower.size_final_action_queries = int(self.cfg.actor.get("size_final_action_queries", 0))
        if self.cfg.data.get("size_guided") or self.cfg.data.get("size_phase_clip"):
            model.sft_forward = MethodType(phase_loss, model)
        if self.cfg.actor.get("prompt_length", 0):
            train_prompt(model, self.cfg.actor.prompt_length, self.cfg.actor.get("frozen_prompt"),
                         initialize_from_task=self.cfg.actor.get("size_initial_guide_from_task", False))
        elif self.cfg.actor.model.openpi.train_expert_only:
            allowed=("paligemma_with_expert.gemma_expert.","action_in_proj.","action_out_proj.","time_mlp_in.","time_mlp_out.")
            trainable={k:p.numel() for k,p in model.named_parameters() if p.requires_grad}
            unexpected=[k for k in trainable if not k.startswith(allowed)]
            if unexpected or any(not any(k.startswith(prefix) for k in trainable) for prefix in allowed):
                raise ValueError(f"Unexpected action expert gradient scope: {unexpected}")
            if self._rank==0:
                job=Path(self.cfg.runner.logger.log_path)/self.cfg.runner.logger.experiment_name
                scope=dict(trainable_groups={p:sum(n for k,n in trainable.items() if k.startswith(p)) for p in allowed},
                           trainable_parameters=sum(trainable.values()),total_parameters=sum(p.numel() for p in model.parameters()),
                           vlm_frozen=all(not p.requires_grad for p in model.paligemma_with_expert.paligemma.parameters()))
                (job/"trainable-scope.json").write_text(json.dumps(scope,indent=2))
        if self.cfg.actor.get('size_vision_cache_gib', 0):
            from size_vision_cache import FrameFeatures
            if not self.cfg.data.get('size_manifest'):
                raise ValueError('Frame keys require the sorting PoolWindows loader')
            bank = None
            production_key = self.cfg.actor.get('size_shared_vision_key')
            if self.cfg.actor.get('size_shared_vision'):
                from size_shared_vision import open_for_training
                try:
                    bank = open_for_training(self.cfg, model.paligemma_with_expert)
                except (OSError, ValueError) as error:
                    if not production_key:
                        raise
                    print(f"Shared frame bank unavailable on rank {self._rank}: {error}", flush=True)
            self.frame_features = FrameFeatures(model, self.cfg.actor.size_vision_cache_gib, shared=bank,
                                                agreed_shared=bool(production_key))
        if self.cfg.actor.get("size_sort_gate") == "pair":
            from size_sort_gate import bind_gate
            bind_gate(model, "pair")
        return model

    def get_train_model_output(self, batch):
        if self.cfg.actor.get("size_trim_text", False):
            from size_input_staging import text_width
            self.model.module.size_text_width = text_width(batch[0].tokenized_prompt_mask)
        cache = getattr(self, 'frame_features', None)
        if cache is not None:
            with cache.batch(batch[-1]):
                result = self._size_model_output(batch[:-1])
            if cache.batch_count and (cache.batch_count == 1 or cache.batch_count % 500 == 0) and not cache.disabled:
                job = Path(self.cfg.runner.logger.log_path) / self.cfg.runner.logger.experiment_name
                receipt = job / f'vision-cache-rank-{self._rank}.json'
                temporary = receipt.with_suffix(f'.{os.getpid()}.tmp')
                temporary.write_text(json.dumps(cache.stats()))
                temporary.replace(receipt)
            return result
        if self.cfg.actor.get('size_vision_trial_keys'):
            batch = batch[:-1]
        return self._size_model_output(batch)

    def _size_model_output(self, batch):
        layers = self.cfg.actor.get("size_retained_layers", ())
        if not layers:
            return super().get_train_model_output(batch)
        with retain_joint_layers(layers, self.cfg.actor.get("size_saved_mlp_layers", ())) as calls:
            result = super().get_train_model_output(batch)
        if not getattr(self, "_retention_recorded", False):
            if set(calls) != set(range(18)) or set(calls.values()) != {1}:
                raise RuntimeError(f"Unexpected joint-layer forward calls: {calls}")
            job = Path(self.cfg.runner.logger.log_path) / self.cfg.runner.logger.experiment_name
            receipt = dict(retained=list(layers), joint_layers=len(calls), rank=self._rank,
                           micro_batch=self.micro_batch_size, accumulation=self.gradient_accumulation)
            (job / f"activation-policy-rank-{self._rank}.json").write_text(json.dumps(receipt))
            self._retention_recorded = True
        return result

    def build_dataloader(self, data_paths, eval_dataset=False):
        if self.cfg.data.get("size_manifest") and not eval_dataset:
            return build_loader(self.cfg, self._world_size, self._rank)
        return super().build_dataloader(data_paths, eval_dataset)

    def get_max_steps_per_epoch(self):
        if self.cfg.data.get("size_manifest"):
            return self.cfg.runner.max_steps
        return super().get_max_steps_per_epoch()

    @record_oom("save")
    def save_checkpoint(self, save_path, step=0):
        started=time.monotonic()
        folder = Path(save_path).parent
        if not self.cfg.actor.get("prompt_length", 0):
            policy = {"kind":"full", "update_scope":"action_expert" if self.cfg.actor.model.openpi.train_expert_only else "full",
                      "base_model":self.cfg.actor.size_original_model, "step":step,
                      "trained_from":str(self.cfg.actor.model.model_path)}
            if self._save_tiered_checkpoint(save_path, step, policy, started):
                return
            if self.cfg.actor.get("size_async_checkpoint", False):
                from size_async_checkpoint import HostCheckpointWriter
                if not hasattr(self, "_size_writer"):
                    self._size_writer = HostCheckpointWriter(self)
                if self._size_writer.save(save_path, step, self.cfg, super().save_checkpoint, policy):
                    return
            fast_job = folder.parents[1]
            fast_policy = fast_job/"fast-working-v1.json"
            if self._rank == 0 and fast_policy.is_file():
                import shutil
                limits = json.loads(fast_policy.read_bytes())
                free_gib = shutil.disk_usage(fast_job).free / 2**30
                if free_gib < 51.5 + limits["reserve_gib"]:
                    print(f"Checkpoint free space {free_gib:.1f} GiB; using the fast working volume",flush=True)
            super().save_checkpoint(save_path, step)
            if self._rank == 0:
                (folder / "size_policy.json").write_text(json.dumps(policy))
        else:
            with FSDP.summon_full_params(self.model, recurse=False, writeback=False):
                if self._rank == 0:
                    save_atomic(portable_weights(self.model.module), folder / "size_prompt.pt")
            save_atomic(dict(optimizer=self.optimizer.state_dict(), scheduler=self.lr_scheduler.state_dict(),
                             rng=get_rng_state()), folder / f"prompt-rank-{self._rank}.pt")
            if self._rank == 0:
                (folder / "size_policy.json").write_text(json.dumps({
                    "kind":"prompt","base_model": str(self.cfg.actor.model.model_path), "step": step,
                    "stage": "guide" if self.cfg.actor.get("frozen_prompt") else "task",
                    "rows": self.cfg.actor.prompt_length}))
        torch.distributed.barrier()
        if folder.name == f"global_step_{step}" and (folder.parents[1]/"fast-working-v1.json").is_file():
            error = [None]
            if self._rank == 0:
                from size_tiered_checkpoint import sync_dir, write_json
                try:
                    for payload in folder.rglob("*"):
                        if payload.is_file():
                            with payload.open("rb") as stream:
                                os.fsync(stream.fileno())
                    for directory in sorted((p for p in folder.rglob("*") if p.is_dir()),key=lambda p:-len(p.parts)):
                        sync_dir(directory)
                    write_json(folder/"size_complete.json",dict(step=step,stage=self.cfg.runner.logger.experiment_name,
                               save_seconds=time.monotonic()-started,storage="fast-working-v1"))
                    sync_dir(folder.parent)
                except OSError as exc:
                    error[0]=str(exc)
            torch.distributed.broadcast_object_list(error,src=0)
            if error[0]:
                raise OSError(f"Could not commit the fast checkpoint: {error[0]}")
            return
        if self._rank == 0:
            marker = Path(save_path).parent / "size_complete.json"
            tmp = marker.with_suffix(".partial")
            tmp.write_text(json.dumps({"step":step,"stage":self.cfg.runner.logger.experiment_name,
                                      "save_seconds":time.monotonic()-started}))
            tmp.replace(marker)
        torch.distributed.barrier()

    def _save_tiered_checkpoint(self, save_path, step, policy, started):
        settings = self.cfg.actor.get("size_tiered_checkpoint")
        if not settings:
            return False
        if Path(save_path).parent.name != f"global_step_{step}":
            return False  # Keep the original runner's best_model behavior.
        import size_tiered_checkpoint as storage
        info = [None]
        if self._rank == 0:
            try:
                mode = storage.mode_for_save(settings, step)
                if mode:
                    config = storage.read(Path(settings["hot"]) / storage.CONFIG)
                    stage = storage.prepare_save(config, Path(save_path).parent, step)
                    info[0] = dict(mode=mode, stage=str(stage), config=config)
                else:
                    info[0] = dict(fallback="native")
            except (OSError, ValueError) as exc:
                info[0] = dict(fallback=str(exc))
                try:
                    storage.write_json(Path(settings["report"]), dict(
                        step=step, saved=False, fallback="native_data2", reason=str(exc)))
                except OSError:
                    pass
        torch.distributed.broadcast_object_list(info, src=0)
        if "fallback" in info[0]:
            return False  # No native collective has run yet: all ranks take the old saver.
        stage = Path(info[0]["stage"])
        super().save_checkpoint(str(stage / "actor"), step)
        policy_error = [None]
        if self._rank == 0:
            try:
                storage.write_json(stage / "size_policy.json", policy)
            except OSError as exc:
                policy_error[0] = str(exc)
        torch.distributed.broadcast_object_list(policy_error, src=0)
        if policy_error[0]:
            raise RuntimeError(f"Hot checkpoint metadata failed; previous checkpoint retained: {policy_error[0]}")
        result = [None]
        if self._rank == 0:
            try:
                receipt = storage.commit_save(info[0]["config"], stage, step, started)
                storage.write_json(Path(settings["report"]), dict(
                    saved=True, mode=info[0]["mode"], checkpoint=str(Path(settings["hot"]) / f"global_step_{step}"),
                    logical_checkpoint=str(Path(save_path).parent), receipt=receipt))
            except Exception as exc:
                result[0] = f"{type(exc).__name__}: {exc}"
                try:
                    storage.write_json(Path(settings["report"]), dict(
                        saved=False, step=step, fallback="resume_previous_complete",
                        staging=str(stage), error=result[0]))
                except OSError:
                    pass
        torch.distributed.broadcast_object_list(result, src=0)
        if result[0]:
            raise RuntimeError(f"Hot checkpoint not committed; previous complete checkpoint retained: {result[0]}")
        return True

    def load_checkpoint(self, load_path):
        if not self.cfg.actor.get("prompt_length", 0):
            return super().load_checkpoint(load_path)
        folder = Path(load_path).parent
        saved = torch.load(folder / "size_prompt.pt", map_location="cpu", weights_only=True)
        with FSDP.summon_full_params(self.model, recurse=False, writeback=True), torch.no_grad():
            pairs = self.model.module.size_prompts
            if saved["order"] != list(pairs):
                raise ValueError("Prompt order differs on resume")
            for key in saved["order"]:
                pairs[key].load_state_dict(saved[key], strict=True)
        state = torch.load(folder / f"prompt-rank-{self._rank}.pt", map_location="cpu", weights_only=False)
        self.optimizer.load_state_dict(state["optimizer"])
        self.lr_scheduler.load_state_dict(state["scheduler"])
        set_rng_state(state["rng"])
