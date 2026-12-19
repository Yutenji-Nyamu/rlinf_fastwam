"""GAR v1 bridge for eager OpenPI PI0Pytorch. Inputs use the base action normalizer."""
from contextvars import ContextVar
from types import MethodType

import torch
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch

from conditioning115 import impose


_condition = ContextVar("gar_condition", default=None)


def _embed_suffix(self, state, noisy_actions, timestep):
    ctx = _condition.get()
    if ctx is None or ctx[0] is not self:
        return PI0Pytorch.embed_suffix(self, state, noisy_actions, timestep)
    _, goals, known = ctx
    # Capture the actual tensors before entering checkpointed projections.
    tokens, pad, att, time = PI0Pytorch.embed_suffix(
        self, state, impose(noisy_actions, goals, known), timestep
    )
    marker = self.gar_mask_proj(known.to(self.gar_mask_proj.weight.dtype))
    return tokens + marker.to(tokens.dtype), pad, att, time


def install(model):
    """After loading the base model, before wrapping with FSDP/creating optimizer."""
    if not model.pi05 or hasattr(model, "gar_mask_proj"):
        raise ValueError("Expected unmodified π0.5")
    if getattr(model.embed_suffix, "__func__", None) is not PI0Pytorch.embed_suffix:
        raise ValueError("Inspect custom suffix before installing GAR")
    base = model.action_in_proj
    model.gar_mask_proj = torch.nn.Linear(14, base.out_features, bias=False,
                                          device=base.weight.device, dtype=base.weight.dtype)
    torch.nn.init.zeros_(model.gar_mask_proj.weight)
    update = ("paligemma_with_expert.gemma_expert.", "action_in_proj.", "action_out_proj.",
              "time_mlp_in.", "time_mlp_out.", "gar_mask_proj.")
    for name, param in model.named_parameters():
        param.requires_grad_(name.startswith(update))
    model.embed_suffix = MethodType(_embed_suffix, model)


def _call(model, goals, known, fn, *args, **kwargs):
    if not hasattr(model, "gar_mask_proj"):
        raise ValueError("Install GAR on the base π0.5 model first")
    shape = (goals.shape[0], model.config.action_horizon, 14)
    if known.dtype != torch.bool or known.shape != shape or goals[..., :14].shape != shape:
        raise ValueError("Expected a boolean [batch,horizon,14] mask matching normalized goals")
    token = _condition.set((model, goals, known))
    try:
        return fn(model, *args, **kwargs)
    finally:
        _condition.reset(token)


def loss(model, obs, actions, known, valid, noise=None, time=None):
    """Official expert windows, episode tail padded with the last real command."""
    if valid.shape != known.shape[:2] or valid.dtype != torch.bool:
        raise ValueError("Expected boolean valid timesteps [batch,horizon]")
    if known.dtype != torch.bool or actions.shape[-1] != model.config.action_dim:
        raise ValueError("Use boolean markers and the padded base action dimension")
    known = known & valid[..., None]
    errors = _call(model, actions, known, PI0Pytorch.forward, obs, actions, noise=noise, time=time)
    use = valid[..., None] & ~known
    # The expert sampler guarantees at least one unknown target per window.
    return (errors[..., :14].masked_fill(~use, 0).sum((1, 2)) / use.sum((1, 2))).mean()


@torch.no_grad()
def sample(model, obs, goals, known, noise=None, steps=10):
    """Supply normalized tool targets. The other cells in goals are never read."""
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("A positive denoising step count is required")
    actions = _call(model, goals, known, PI0Pytorch.sample_actions,
                    goals.device, obs, noise=noise, num_steps=steps)
    return impose(actions, goals, known)
