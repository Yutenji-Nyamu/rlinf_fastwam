"""Linux CPU-only race, interruption, identity and byte checks on synthetic GAR rows."""
from pathlib import Path
import json
import multiprocessing
import os
import random
import statistics
import tempfile
import time
from unittest.mock import patch

import torch

from gar_shared130 import SharedPrefix, SHAPE, ROW_BYTES


def row(index):
    g = torch.Generator().manual_seed(index + 130)
    return torch.randint(-127, 128, SHAPE, generator=g, dtype=torch.int8).to(torch.bfloat16)


def key(i):
    return i, b"abc", b"def", b"1", b"1", b"1"


def writer(root, spec, indices):
    bank = SharedPrefix(root, spec)
    bank.update((key(i), row(i)) for i in indices)
    assert not bank.failed


def verify(root):
    spec = dict(frames=18, vision="abc", frozen="base")
    fork = multiprocessing.get_context("fork")
    processes = [fork.Process(target=writer, args=(root, spec, indices))
                 for indices in (range(10), range(15, 5, -1))]
    for process in processes:
        process.start()
    for process in processes:
        process.join()
        assert process.exitcode == 0

    bank = SharedPrefix(root, spec)
    assert bank.initial == 16 and len(bank) == 16
    stage = torch.empty((16, *SHAPE), dtype=torch.bfloat16)
    keys = [key(i) for i in range(16)]
    assert bank.prepare(keys, stage) == (True, {})
    for i in range(16):
        assert torch.equal(stage[i].view(torch.uint8), row(i).view(torch.uint8))
    assert not bank.prepare([(0, b"ab", b"cdef", *key(0)[3:])], stage[:1])[0]
    assert not bank.prepare([(*key(0)[:-1], b"0")], stage[:1])[0]
    for field in ("vision", "frozen"):
        assert len(SharedPrefix(root, dict(spec, **{field: "changed"}))) == 0

    # Drop the commit byte after the actual payload and digest have been written.
    native = os.pwrite
    def interrupted(fd, data, position):
        return 0 if len(data) == 1 else native(fd, data, position)
    with patch("os.pwrite", interrupted):
        bank.update([(key(16), row(16))])
    assert bank.failed
    bank = SharedPrefix(root, spec)
    assert bank.prepare([key(16)], stage[:1]) == (False, {key(16): 0})
    bank.update([(key(16), row(16))])
    assert bank.prepare([key(16)], stage[:1]) == (True, {})
    assert torch.equal(stage[0], row(16))
    with patch("numpy.copyto", side_effect=OSError("Synthetic read failure")):
        assert bank.prepare([key(0)], stage[:1]) == (False, {})
    assert bank.failed
    bank = SharedPrefix(root, spec)
    local = [row(i) for i in range(16)]
    timings = {"shared": [], "local": []}
    for i in range(14):
        order = random.Random(i).sample(range(16), 16)
        for mode in (("shared", "local") if i % 2 else ("local", "shared")):
            t = time.perf_counter()
            if mode == "local":
                for out, index in zip(stage, order):
                    out.copy_(local[index])
            else:
                assert bank.prepare([key(j) for j in order], stage)[0]
            elapsed = time.perf_counter() - t
            if i >= 2:
                timings[mode].append(elapsed)
            if i in (0, 13):
                assert all(torch.equal(stage[j], local[k]) for j, k in enumerate(order))
    print(json.dumps(dict(equal=True, initial=16, interrupted_recovered=True,
                          rows=len(bank), row_bytes=ROW_BYTES, allocated=bank.report()["allocated_bytes"],
                          median_ms={k: round(statistics.median(v)*1000, 3) for k,v in timings.items()})))


if __name__ == "__main__":
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="gar-check130-") as tmp:
        verify(Path(tmp))
