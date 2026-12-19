"""Opt-in ablations for the existing two-card GAR intermission. Never used in production."""
from collections import Counter
from contextlib import contextmanager, nullcontext
from unittest.mock import patch

import torch


def variants():
    return ["base", "ffn12", "retain12", "retain15", "retain18", "repeat",
            "stage", "prefetch", "fuse", "cache_fill", "cache_full", "cache"]


@contextmanager
def fusion(hits):
    from transformers.models.gemma import modeling_gemma as g
    from size_slot2_attention_trial import ScaleMask
    native = g.eager_attention_forward

    def run(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        if (query.shape[-2] != 1018 or key.shape[-2] != 1018 or dropout != 0
                or query.dtype != torch.bfloat16 or attention_mask is None or attention_mask.requires_grad):
            return native(module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs)
        k = g.repeat_kv(key, module.num_key_value_groups)
        v = g.repeat_kv(value, module.num_key_value_groups)
        hits["fused"] += 1
        scores = ScaleMask.apply(query @ k.transpose(2, 3), attention_mask, scaling)
        probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
        return (probs @ v).transpose(1, 2).contiguous(), None

    with patch.object(g, "eager_attention_forward", run):
        yield


class Experiments:
    def __init__(self, worker, batches):
        self.worker, self.batches = worker, batches
        self.cache = None

    def prepare(self, mode):
        self.hits = Counter()
        self.stager = None
        self.fsdp = []
        w = self.worker
        if mode == "cache_fill":
            from gar_cache124 import PrefixCache
            self.cache = PrefixCache(w)
        if mode == "stage":
            from size_input_staging import StagedBatches
            self.stager = StagedBatches((self.batches[i % 4] for i in range(16)), w.frame_features)
            w.data_iter = self.stager
            w._probe_continuous = True
        if mode == "prefetch":
            from torch.distributed.fsdp import BackwardPrefetch, FullyShardedDataParallel as FSDP
            for mod in FSDP.fsdp_modules(w.model):
                self.fsdp.append((mod, mod.backward_prefetch))
                mod.backward_prefetch = BackwardPrefetch.BACKWARD_PRE
            self.hits["prefetch_modules"] = len(self.fsdp)

    def step(self, mode, i):
        if mode == "ffn12":
            from gar_ffn124 import ffn12
            return ffn12(self.hits)
        if mode == "fuse":
            return fusion(self.hits)
        if mode.startswith("cache") and (mode != "cache_fill" or i < 8):
            return self.cache.step(mode, self.batches[i % 4], i)
        return nullcontext()

    def finish(self, mode, row):
        for mod, previous in self.fsdp:
            mod.backward_prefetch = previous
        if self.stager is not None:
            self.hits["staged"] = self.stager.match_count
            self.worker._probe_continuous = False
            self.worker.frame_features.stager = None
            self.worker.data_iter = iter(())
        if mode.startswith("cache"):
            row["cache124"] = self.cache.report()
            row["equal"] &= row["cache124"]["valid_equal"]
        if mode in ("ffn12", "stage", "prefetch", "fuse"):
            row["hits"] = dict(self.hits)
            row["applied"] = {"ffn12": self.hits["saved"] == self.hits["replayed"] == 180,
                              "stage": self.hits["staged"] == 15,
                              "prefetch": self.hits["prefetch_modules"] > 1,
                              "fuse": self.hits["fused"] >= 270}[mode]
