"""Disposable GAR prefix-KV experiment for gar_speed_worker123.

Use one PrefixCache(worker) for an eight-update cache_fill (four real batches
twice), then cache or cache_full. Wrap the entire run_update in
cache.step(mode, batch, i). The native SigLIP bank and input path stay on.
Host gathering and one H2D copy occur inside the timed model forward.
"""
from contextlib import contextmanager
from time import perf_counter
from unittest.mock import patch

import torch
import torch.utils.checkpoint as cp
from openpi.models_pytorch.gemma_pytorch import modeling_gemma as gemma


def row_keys(batch):
    # Frame IDs identify the immutable three views in this worker. Include the
    # actual tokenized instruction + state and masks, even for a repeated ID.
    obs, _, _, frames = batch
    inputs = [obs.tokenized_prompt, obs.tokenized_prompt_mask, *obs.image_masks.values()]
    rows = [torch.as_tensor(t).reshape(len(frames), -1).contiguous().numpy() for t in inputs]
    return [(int(frame), *(x[i].tobytes() for x in rows)) for i, frame in enumerate(frames)]


def cached_forward(tower, kv, retain, full, attention_mask=None, position_ids=None,
                   past_key_values=None, inputs_embeds=None, use_cache=None, adarms_cond=None):
    """The action branch of OpenPI's joint Gemma layer, using post-RoPE prefix keys."""
    prefix, hidden = inputs_embeds
    n, length = prefix.size(1), hidden.size(1)
    assert (n, length) == (968, 50) and past_key_values is None and not use_cache
    expert = tower.gemma_expert.model
    vlm = tower.paligemma.language_model
    cond = adarms_cond[1]
    cos, sin = tower.paligemma.model.language_model.rotary_emb(
        prefix.new_empty((), dtype=kv.dtype), position_ids)
    mask = attention_mask if full else attention_mask[..., n:, :]

    def action_layer(idx, x):
        layer = expert.layers[idx]
        attn = layer.self_attn
        ref = vlm.layers[idx].self_attn
        h, gate = layer.input_layernorm(x, cond=cond)
        shape = (*h.shape[:-1], -1, attn.head_dim)
        q = attn.q_proj(h).view(shape).transpose(1, 2)
        k = attn.k_proj(h).view(shape).transpose(1, 2)
        v = attn.v_proj(h).view(shape).transpose(1, 2)
        q, k = gemma.apply_rotary_pos_emb(q, k, cos[:, n:], sin[:, n:], unsqueeze_dim=1)
        k = torch.cat((kv[:, idx, 0], k), dim=2)
        v = torch.cat((kv[:, idx, 1], v), dim=2)
        if full:
            # Same GEMM dimensions as baseline. Discarded queries have zero
            # upstream gradient. Their original states need not be materialized.
            q = torch.nn.functional.pad(q, (0, 0, n, 0))
        out, _ = gemma.eager_attention_forward(ref, q, k, v, mask, ref.scaling)
        out = out[:, -length:].reshape(x.size(0), length, -1)
        out = attn.o_proj(out.to(attn.o_proj.weight.dtype))
        out = gemma._gated_residual(x, out, gate)
        residual = out if getattr(tower, "size_reuse_residual", False) else out.clone()
        out, gate = layer.post_attention_layernorm(out, cond=cond)
        if layer.mlp.up_proj.weight.dtype == torch.bfloat16:
            out = out.to(torch.bfloat16)
        return gemma._gated_residual(residual, layer.mlp(out), gate)

    for idx in range(len(expert.layers)):
        if idx in retain:
            hidden = action_layer(idx, hidden)
        else:
            hidden = cp.checkpoint(action_layer, idx, hidden, use_reentrant=False, preserve_rng_state=False)

    def final_norm(x):
        return expert.norm(x, cond=cond)[0]

    out = cp.checkpoint(final_norm, hidden, use_reentrant=False, preserve_rng_state=False)
    return [None, out], None


class PrefixCache:
    def __init__(self, worker):
        self.worker = worker
        model = worker.model.module
        self.tower = model.paligemma_with_expert
        vlm = self.tower.paligemma
        if (hasattr(model, "size_prompts") or any(p.requires_grad for p in vlm.parameters())
                or model.config.sft_image_augmentation or not model.pi05):
            raise ValueError("Requires GAR with frozen image/text, no prompts and clean observations")
        self.layers = {id(layer.self_attn): i for i, layer in enumerate(vlm.language_model.layers)}
        assert len(self.layers) == 18 and worker.micro_batch_size == 16
        self.bank = {}
        self.checks = []
        self.transfers = {}
        self.stage = None

    def _gather(self, keys):
        for dest, key in zip(self.stage, keys, strict=True):
            dest.copy_(self.bank[key])

    @contextmanager
    def step(self, mode, batch, i):
        if mode == "cache_fill":
            with self._fill(batch, i):
                yield
            return
        if mode not in ("cache", "cache_full"):
            yield
            return
        kv = None

        def forward(*args, **kwargs):
            nonlocal kv
            if kv is None:
                start = perf_counter()
                self._gather(row_keys(batch))
                gather = (perf_counter() - start) * 1000
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                begin.record()
                kv = self.stage.to("cuda", non_blocking=True)
                end.record()
                self.transfers.setdefault(mode, []).append((i, gather, begin, end))
            return cached_forward(self.tower, kv, self.worker.cfg.actor.size_retained_layers,
                                  mode == "cache_full", *args, **kwargs)

        with patch.object(self.tower, "forward", new=forward):
            yield
        if kv is None:
            raise RuntimeError("Cached joint forward was not called")

    @contextmanager
    def _fill(self, batch, i):
        native = gemma.eager_attention_forward
        keys = row_keys(batch)
        seen = set()
        states = valid = None

        def observe(module, q, k, v, mask, scaling, *args, **kwargs):
            nonlocal states, valid
            idx = self.layers.get(id(module))
            # Recomputed layers in backward must not publish a second copy.
            if idx is not None and idx not in seen:
                seen.add(idx)
                assert k.shape == v.shape == (16, 1, 1018, 256) and k.dtype == v.dtype == torch.bfloat16
                if states is None:
                    states = k.new_empty((16, 18, 2, 1, 968, 256))
                    allowed = mask[:, 0] == 0
                    valid = allowed[:, -1, :968]
                    # Valid prefix positions cannot read actions. Every action
                    # and valid prefix query sees the same set of prefix keys.
                    assert not allowed[:, :968, 968:].any()
                    assert torch.equal(allowed[:, :968, :968], valid[:, :, None] & valid[:, None, :])
                    assert torch.equal(allowed[:, 968:, :968], valid[:, None, :].expand(-1, 50, -1))
                states[:, idx, 0].copy_(k.detach()[:, :, :968])
                states[:, idx, 1].copy_(v.detach()[:, :, :968])
            return native(module, q, k, v, mask, scaling, *args, **kwargs)

        with patch.object(gemma, "eager_attention_forward", new=observe):
            yield
        if len(seen) != 18:
            raise RuntimeError(f"Expected all 18 GAR layers, captured {sorted(seen)}")
        if i < 4:
            for key, row in zip(keys, states.cpu().unbind(), strict=True):
                self.bank.setdefault(key, row)
            if self.stage is None:
                self.stage = torch.empty_like(states, device="cpu", pin_memory=True)
            return
        # Fully masked padding queries can still get uniform probabilities
        # under OpenPI's finite additive mask. Check those tokens separately.
        self._gather(keys)
        diff = (states != self.stage.to(states.device)).any(-1).squeeze(-2)
        used = valid[:, None, None, :]
        self.checks.append(dict(step=i, valid_tokens=int(valid.sum()), total_tokens=valid.numel(),
                                valid_changed_kv=(diff & used).sum((0, 3)).tolist(),
                                padding_changed_kv=(diff & ~used).sum((0, 3)).tolist()))

    def report(self):
        torch.cuda.synchronize()
        size = self.stage.numel() * self.stage.element_size()
        same = len(self.checks) == 4 and not any(
            n for check in self.checks for pair in check["valid_changed_kv"] for n in pair)
        return dict(entries=len(self.bank), checks=list(self.checks), valid_equal=same,
                    bytes_per_batch=size, projected_bytes_13460=size // 16 * 13460,
                    transfers={mode: [dict(step=i, gather_ms=g, h2d_ms=a.elapsed_time(b))
                                      for i, g, a, b in events] for mode, events in self.transfers.items()})
