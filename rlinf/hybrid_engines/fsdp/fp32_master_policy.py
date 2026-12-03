"""FP32 optimizer parameters with OpenPI's existing per-module compute dtypes.

Uses FSDP1's documented MixedPrecision and CustomPolicy. The native wrapping
boundaries, frozen parameters, and forward input types are retained.
"""
import torch
from torch.distributed.fsdp import MixedPrecision
from torch.distributed.fsdp.wrap import CustomPolicy


def fp32_master_native_policy(model, native_policy):
    # GemmaModel.forward chooses its activation dtype by looking at the first
    # q_proj *before* FSDP unshards its BF16 compute view. Preserve that choice
    # explicitly: its externally visible master parameter will now be FP32.
    model._fp32_master_expert_compute_dtype = (
        model.paligemma_with_expert.gemma_expert.model.layers[0].self_attn.q_proj.weight.dtype
    )
    targets = {m for m in model.modules() if m is not model and native_policy(
        module=m, recurse=False, nonwrapped_numel=0
    )}

    def managed_parameters(module):
        yield from module.parameters(recurse=False)
        for child in module.children():
            if child not in targets:
                yield from managed_parameters(child)

    policies = {}
    audit = []
    names = {m: name for name, m in model.named_modules()}
    for module in [model, *targets]:
        parameters = list(dict.fromkeys(managed_parameters(module)))
        dtypes = {p.dtype for p in parameters}
        trainable = {p.requires_grad for p in parameters}
        if len(dtypes) > 1 or len(trainable) > 1:
            raise ValueError(f"Native FSDP unit is not uniform: {names[module]} "
                             f"{dtypes=} {trainable=}")
        dtype = next(iter(dtypes), None)
        policies[module] = MixedPrecision(
            param_dtype=dtype,
            reduce_dtype=torch.float32 if True in trainable else None,
            buffer_dtype=None,
            cast_forward_inputs=False,
            cast_root_forward_inputs=False,
        )
        audit.append(dict(module=names[module], compute=str(dtype),
                          trainable=True in trainable,
                          numel=sum(p.numel() for p in parameters)))

    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.float()
    model._fp32_master_precision_audit = audit
    return CustomPolicy(lambda m: {"mixed_precision": policies[m]}
                        if m in targets else False), policies[model]
