"""Keep selected joint-layer forward activations for the two-rank size-task update."""
from collections import Counter
from contextlib import contextmanager
from unittest.mock import patch

import torch.utils.checkpoint as checkpointing
import torch

SIX_JOINT_LAYERS = (2, 5, 8, 11, 14, 17)


@contextmanager
def retain_joint_layers(layers, save_mlp_layers=(), host_mlp_layers=()):
    original = checkpointing.checkpoint
    calls = Counter()

    def apply(function, *args, **kwargs):
        if (function.__module__ in ("openpi.models_pytorch.gemma_pytorch",
                                    "upstream.openpi.models_pytorch.gemma_pytorch") and
                function.__name__ == "compute_layer_complete"):
            index = args[0]
            calls[index] += 1
            if index in layers:
                return function(*args)
            if index in host_mlp_layers:
                from size_host_activation import contexts
                kwargs["context_fn"] = contexts
            elif index in save_mlp_layers:
                def policy(ctx, op, *inputs, **kw):
                    if op == torch.ops.aten.mm.default and tuple(inputs[1].shape) == (2048, 16384):
                        return checkpointing.CheckpointPolicy.MUST_SAVE
                    return checkpointing.CheckpointPolicy.PREFER_RECOMPUTE
                kwargs["context_fn"] = lambda: checkpointing.create_selective_checkpoint_contexts(policy)
        return original(function, *args, **kwargs)

    with patch.object(checkpointing, "checkpoint", apply):
        yield calls
