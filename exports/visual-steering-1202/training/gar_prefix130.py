"""Optional GAR prefix reuse for the two-card B32 recipe.

Select GarWorker125 and set actor.gar_prefix125 to the validated mode
"cache_full". Set actor.gar_shared130 for a shared, persistent host bank.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import json
from unittest.mock import patch

import torch
import torch.distributed as dist

from gar_cache124 import PrefixCache, gemma, row_keys
from gar_worker117 import GarWorker


class LazyPrefix(PrefixCache):
    def __init__(self, worker, mode):
        super().__init__(worker)
        if mode != "cache_full" or worker.gradient_accumulation != 1:
            raise ValueError("Expected one GAR B32 update and a validated prefix mode")
        self.mode = mode
        self.batches = self.warm_batches = self.peer_misses = 0
        self.first_hit_step = None
        self.recent = deque(maxlen=100)
        self.pool = None
        self.shared = False
        namespace = worker.cfg.actor.get("gar_shared130", False)
        if namespace:
            from gar_shared130 import SHAPE, open_bank
            try:
                self.bank = open_bank(worker, namespace)
            except (OSError, ValueError, KeyError) as exc:
                print("gar_shared130 unavailable, retaining local cache:", repr(exc), flush=True)
            else:
                self.shared = True
                self.stage = torch.empty((16, *SHAPE), device="cpu", dtype=torch.bfloat16, pin_memory=True)

    def _gather(self, keys):
        if self.shared:
            return  # The shared reader populated this batch before the collective vote.
        if not self.worker.cfg.actor.get("gar_parallel_gather126", False):
            return super()._gather(keys)
        if self.pool is None:
            self.pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="gar-prefix")
        # No arithmetic. Each CPU copy writes its own row. Finish all rows before H2D.
        list(self.pool.map(torch.Tensor.copy_, self.stage, [self.bank[k] for k in keys]))

    @contextmanager
    def _collect(self, missing):
        # Collect the first post-RoPE K/V only. Backward may replay layers.
        native = gemma.eager_attention_forward
        seen = set()
        indices = torch.tensor(list(missing.values()), device="cuda", dtype=torch.long)
        states = torch.empty((len(missing), 18, 2, 1, 968, 256), device="cuda", dtype=torch.bfloat16)

        def observe(module, q, k, v, mask, scaling, *args, **kwargs):
            idx = self.layers.get(id(module))
            if idx is not None and idx not in seen:
                seen.add(idx)
                assert k.shape == v.shape == (16, 1, 1018, 256) and k.dtype == v.dtype == states.dtype
                for side, tensor in enumerate((k, v)):
                    torch.index_select(tensor.detach()[:, :, :968], 0, indices, out=states[:, idx, side])
            return native(module, q, k, v, mask, scaling, *args, **kwargs)

        with patch.object(gemma, "eager_attention_forward", observe):
            yield
        if len(seen) != 18:
            raise RuntimeError(f"Incomplete GAR prefix capture: {sorted(seen)}")
        # Each CPU allocation contains only distinct new rows. Holding a
        # single late miss must never retain storage for a whole batch.
        self.bank.update(zip(missing, states.cpu().unbind(), strict=True))
        if self.stage is None:
            self.stage = torch.empty((16, *states.shape[1:]), device="cpu", dtype=states.dtype, pin_memory=True)

    @contextmanager
    def batch(self, batch):
        keys = row_keys(batch)
        if self.shared:
            available, missing = self.bank.prepare(keys, self.stage)
        else:
            missing = {key: i for i, key in enumerate(keys) if key not in self.bank}
            available = not missing
        # Skipping the frozen FSDP modules changes the collective sequence.
        # Both ranks must see a complete local batch before either skips.
        # A new worker must first verify the native 18-layer path, even if
        # the preceding training stage populated every row in the bank.
        verify = bool(self.worker.cfg.actor.get("size_retained_layers")) and not getattr(
            self.worker, "_retention_recorded", False)
        cold = torch.tensor(int(not available or verify), dtype=torch.int32, device="cuda")
        dist.all_reduce(cold, op=dist.ReduceOp.MAX)
        warm = not cold.item()
        if warm:
            with super().step(self.mode, batch, self.batches):
                yield
            self.transfers.clear()  # The timing probe keeps CUDA events for every hit.
        elif missing:
            with self._collect(missing):
                yield
        elif available:
            yield
            self.peer_misses += int(not verify)
        else:
            yield  # No publish on key conflict or shared storage failure.

        self.batches += 1
        self.warm_batches += int(warm)
        self.recent.append(warm)
        step = self.worker.step117
        if warm and self.first_hit_step is None:
            self.first_hit_step = step
        if (self.batches <= 2 or step == self.first_hit_step or step % 100 == 0
                or step == self.worker.cfg.runner.max_steps):
            path = self.worker.job117 / f"prefix125-rank-{self.worker._rank}.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.stats()))
            tmp.replace(path)

    def stats(self):
        size = self.stage.numel() * self.stage.element_size() if self.stage is not None else 0
        entries = len(self.bank)
        return dict(rank=self.worker._rank, mode=self.mode, step=self.worker.step117,
                    entries=entries, stored_bytes=entries * (size // 16),
                    batches=self.batches, warm_batches=self.warm_batches, peer_misses=self.peer_misses,
                    first_hit_step=self.first_hit_step, recent_batches=len(self.recent),
                    recent_hits=sum(self.recent), h2d_bytes=self.warm_batches * size,
                    **(self.bank.report() if self.shared else {}))


@contextmanager
def prefix_update(worker, mode):
    """Take the actual batch from RLinf and keep its forward active through backward."""
    if not mode:
        yield
        return
    if not hasattr(worker, "_prefix125"):
        worker._prefix125 = LazyPrefix(worker, mode)
    cache = worker._prefix125
    if cache.mode != mode:
        raise ValueError("Changing the GAR prefix mode requires a fresh worker")
    original = worker.get_train_model_output
    with ExitStack() as stack:
        def forward(batch):
            stack.enter_context(cache.batch(batch))
            return original(batch)

        stack.enter_context(patch.object(worker, "get_train_model_output", forward))
        yield


class GarWorker125(GarWorker):
    def run_training(self):
        with prefix_update(self, self.cfg.actor.get("gar_prefix125")):
            return super().run_training()
