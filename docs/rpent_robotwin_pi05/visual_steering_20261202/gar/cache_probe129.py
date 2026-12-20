"""CPU-only GAR storage comparison. Synthetic rows, no training or production bank access."""
import argparse
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import tempfile
import time

SHAPE = (18, 2, 1, 968, 256)
COUNT = 32


def worker(op, folder):
    import torch
    torch.set_num_threads(1)
    path = folder / "rows.bf16"
    # Exercise the real 16-row staging layout without loading model weights.
    def sample(k):
        rng = torch.Generator().manual_seed(129 + k)
        return torch.randint(-127, 128, SHAPE, generator=rng, dtype=torch.int8).to(torch.bfloat16)

    if op == "write":
        with path.open("xb") as f:
            for k in range(COUNT):
                f.write(memoryview(sample(k).view(torch.uint8).numpy()))
        return
    size = path.stat().st_size
    start = time.perf_counter()
    mapped = torch.from_file(str(path), shared=False, size=size // 2,
                             dtype=torch.bfloat16).reshape(COUNT, *SHAPE)
    opened = time.perf_counter() - start
    assert size == COUNT * 17842176
    for k in range(COUNT):
        if not torch.equal(mapped[k].view(torch.uint8), sample(k).view(torch.uint8)):
            raise RuntimeError(f"row mismatch {k}")
    # Materialise an equal-sized process-local reference. Alternate the order.
    private = mapped.clone()
    buf = torch.empty_like(mapped[:16])
    samples = {"private": [], "mapped": []}
    for i in range(22):
        order = random.Random(129 + i).sample(range(COUNT), 16)
        for name in (["private", "mapped"] if i % 2 == 0 else ["mapped", "private"]):
            src = mapped if name == "mapped" else private
            t = time.perf_counter()
            for dest, ix in zip(buf, order, strict=True):
                dest.copy_(src[ix])
            ms = (time.perf_counter() - t) * 1000
            if i >= 2:
                samples[name].append(ms)
        if i in (0, 21):
            assert all(torch.equal(buf[j], private[ix]) for j, ix in enumerate(order))
    print(json.dumps(dict(rows=COUNT, bytes=size, open_ms=round(1000 * opened, 3),
                          median_ms={k: round(statistics.median(v), 3) for k, v in samples.items()},
                          mean_ms={k: round(statistics.mean(v), 3) for k, v in samples.items()})))


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--tmp", default="/dev/shm")
    a.add_argument("--worker", choices=["write", "read"], help=argparse.SUPPRESS)
    args = a.parse_args()
    if args.worker:
        return worker(args.worker, Path(args.tmp))
    with tempfile.TemporaryDirectory(dir=args.tmp, prefix="gar-smoke-") as root:
        for op in ("write", "read"):
            subprocess.run([sys.executable, "-B", __file__, "--worker", op, "--tmp", root],
                           check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES="",
                                               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"))


if __name__ == "__main__":
    main()
