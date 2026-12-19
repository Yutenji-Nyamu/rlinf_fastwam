"""Isolate the GPU down-projection cache in either GAR speed trial."""
from collections import Counter
from contextlib import contextmanager
from functools import partial
from unittest.mock import patch

from size_activation_policy import SIX_JOINT_LAYERS
from size_slot2_memory_trial import retain


@contextmanager
def ffn12(hits=None):
    """Keep the six full layers and count saves and replays on the other twelve."""
    if hits is None:
        hits = Counter()
    chosen = tuple(i for i in range(18) if i not in SIX_JOINT_LAYERS)
    handler = partial(retain, host=False, chosen=chosen, hits=hits)
    with patch("size_worker.retain_joint_layers", handler):
        yield hits
