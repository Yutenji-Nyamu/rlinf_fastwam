"""Stage immutable three-camera features for the next unmodified loader batch."""
from collections import deque

import numpy as np
import torch


def text_width(mask, alignment=8):
    if mask.device.type != "cpu" or mask.ndim != 2 or mask.dtype != torch.bool:
        raise ValueError("Expected a CPU batch of boolean language/state masks")
    used = mask.any(dim=0).nonzero().flatten()
    end = int(used[-1]) + 1 if len(used) else 1
    return min(mask.shape[1], (end + alignment - 1) // alignment * alignment)


class StagedBatches:
    def __init__(self, source, cache):
        self.source = source
        self.bank = cache.shared
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.stream = torch.cuda.Stream(device=self.device)
        self.slots = [None, None]
        self.slot_index = 0
        self.pending = deque()
        self.exhausted = False
        self.match_count = 0
        cache.stager = self

    def __iter__(self):
        return self

    def _read(self):
        try:
            batch = next(self.source)
        except StopIteration:
            self.exhausted = True
            return
        ids = tuple(map(int, batch[-1].tolist()))
        if not self.bank.all_present(ids):
            self.pending.append((batch, ids, None, None))
            return
        shape = (3, len(ids), *self.bank.features.shape[2:])
        slot = self.slots[self.slot_index]
        if slot:
            slot[1].synchronize()
        host = slot[0] if slot and tuple(slot[0].shape) == shape else torch.empty(
            shape, dtype=torch.bfloat16, pin_memory=True)
        target = host.view(torch.uint16).numpy()
        for i, frame in enumerate(ids):
            np.copyto(target[:, i], self.bank.features[frame])
        with torch.cuda.stream(self.stream):
            device = host.to(self.device, non_blocking=True)
            done = self.stream.record_event()
        self.slots[self.slot_index] = (host, done)
        self.slot_index ^= 1
        self.pending.append((batch, ids, device, done))

    def __next__(self):
        while not self.exhausted and len(self.pending) < 2:
            self._read()
        if not self.pending:
            raise StopIteration
        batch, self.keys, self.features, self.event = self.pending.popleft()
        return batch

    def take(self, keys):
        if self.features is None or keys != self.keys:
            return None
        stream = torch.cuda.current_stream(self.device)
        stream.wait_event(self.event)
        self.features.record_stream(stream)
        self.match_count += 1
        return self.features
