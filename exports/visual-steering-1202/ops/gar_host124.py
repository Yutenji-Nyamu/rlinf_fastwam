"""CPU experiments on an immutable GAR vision bank and the actual 9.5k action expert."""
import json
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import torch
from torch.utils._pytree import tree_map
from gar_ae124 import load, compare


def clocks(fn):
    start = time.perf_counter()
    x = fn()
    return x, 1000 * (time.perf_counter() - start)


def stage(root):
    speed = root / "speed123/raw"
    bank = json.loads((speed / "vision-cache-rank-0.json").read_bytes())
    assert bank["frames"] == bank["total"] == 13460
    path = Path("/dev/shm", f"size-siglip-{os.getuid()}", bank["bank"])
    frames = np.memmap(path / "features.bf16", np.uint16, "r", shape=(13460, 3, 256, 2048))
    assert np.fromfile(path / "ready.u8", np.uint8).all()
    groups = []
    for i in range(4):
        for rank in range(2):
            # Local files written by our B32 probe, including OpenPI Observation.
            batch = torch.load(speed / f"batch-{i}-{rank}.pt", map_location="cpu", weights_only=False)
            keys = batch[-1].tolist()
            assert len(keys) == 16 and min(keys) >= 0 and max(keys) < len(frames)
            groups.append(keys)
    dest = np.empty((3, 16, 256, 2048), np.uint16)
    def bulk(keys):
        return tuple(frames[keys, view] for view in range(3))
    def reuse(keys):
        for i, frame in enumerate(keys):
            np.copyto(dest[:, i], frames[frame])
        return dest
    for keys in groups:
        assert np.array_equal(bulk(keys), reuse(keys))
    def sample(a, b):
        result = {"new_ms": [], "reuse_ms": []}
        for j in range(4):
            for k, keys in enumerate(groups):
                functions = [("new_ms", a), ("reuse_ms", b)]
                for name, fn in functions[::1 if (j+k)%2 else -1]:
                    result[name].append(clocks(lambda: fn(keys))[1])
        return {k: round(statistics.median(v), 4) for k, v in result.items()}
    vision = sample(bulk, reuse)
    # Same geometry as the proposed full prefix cache, initialized test bytes.
    size = 18 * 2 * 968 * 256
    rows = np.empty((134, size), np.uint16)
    for i, row in enumerate(rows):
        row.fill(i)
    target = np.empty((16, size), np.uint16)
    def kv(keys):
        for i, key in enumerate(keys):
            np.copyto(target[i], rows[key % len(rows)])
        return target
    def alt(keys):
        return rows[np.array(keys) % len(rows)]
    for keys in groups:
        assert np.array_equal(alt(keys), kv(keys))
    return dict(vision=vision, simulated_kv=sample(alt, kv), groups=len(groups), paired_trials=32,
                frame_rows=len(set(sum(groups, []))), vision_bytes=dest.nbytes, kv_bytes=target.nbytes)


def async_cpu(root):
    # Immutable snapshot before handing off. Measure CPU and disk stages independently.
    source = root / "ae124"
    data = {name: load(source / name) for name in ("ae.pt", "rank0.pt", "rank1.pt")}
    def snapshot():
        return tree_map(lambda t: t.detach().clone() if torch.is_tensor(t) else
                        t.copy() if isinstance(t, np.ndarray) else t, data)
    copy, stage_ms = clocks(snapshot)
    start = []
    def write():
        start.append(time.perf_counter())
        for name, state in copy.items():
            with (target / name).open("xb") as fp:
                torch.save(state, fp)
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(dir=source, prefix="async-scratch-") as tmp:
        target = Path(tmp)
        with ThreadPoolExecutor(1) as pool:
            work, submit_ms = clocks(lambda: pool.submit(write))
            work.result()
        end_ms = (time.perf_counter() - start[0])*1000 if start else 0
        sizes = {name: (target/name).stat().st_size for name in copy}
        for name in copy:
            compare(data[name], load(target/name), name)
    return dict(stage_ms=stage_ms, submit_ms=submit_ms, write_ms=end_ms,
                total_bytes=sum(sizes.values()), equal=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    folder = Path(sys.argv[1])
    data = {}
    for test in (stage, async_cpu):
        data[test.__name__] = test(folder)
        print(test.__name__, data[test.__name__], flush=True)
    with (folder / "ram124.json").open("x") as fp:
        json.dump(data, fp, indent=2)
