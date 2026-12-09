"""Keep selected joint-layer forward activations for the two-rank size-task update."""
from collections import Counter
from contextlib import contextmanager
from unittest.mock import patch

import torch.utils.checkpoint as checkpointing

SIX_JOINT_LAYERS = (2, 5, 8, 11, 14, 17)


@contextmanager
def retain_joint_layers(layers):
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
        return original(function, *args, **kwargs)

    with patch.object(checkpointing, "checkpoint", apply):
        yield calls
