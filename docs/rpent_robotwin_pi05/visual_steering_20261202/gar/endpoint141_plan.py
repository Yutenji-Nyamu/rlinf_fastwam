"""An immutable global-position schedule for independent teacher and student launches."""
import hashlib
import numpy as np
import torch

H = 50
MICRO = 16
GLOBAL = 32
PACK = 16  # prefix batches per independently restartable shard


def make_schedule(pools, seed, updates):
    if list(pools) != ["raw"] or len(pools["raw"]) != 50 or not 0 < updates <= 50000:
        raise ValueError("Official drawer starts and a positive update budget required")
    frames = []
    next_offset = 0
    for row in pools["raw"]:
        (a, b), = row["spans"]
        assert a == 0 and row["offset"] == next_offset and b >= H
        frames.extend(range(next_offset, next_offset + b - H + 1))
        next_offset += b
    assert len(frames) == 11010 and next_offset == 13460
    rng_index = np.fromiter((np.random.default_rng([seed, i]).integers(len(frames))
                 for i in range(updates * GLOBAL)), dtype=np.int64)
    return np.asarray(frames, dtype=np.int64)[rng_index]


def grouped(ids):
    # Sort by number of draws to avoid spending a padded teacher batch on a
    # rare frame next to a common one. Stable ties make the packing reproducible.
    positions = {}
    for k, frame in enumerate(ids):
        positions.setdefault(int(frame), []).append(k)
    order = sorted(positions, key=lambda i: (-len(positions[i]), i))
    blocks = []
    for start in range(0, len(order), MICRO):
        frames = order[start:start + MICRO]
        draw = np.full((len(positions[frames[0]]), MICRO), -1, dtype=np.int64)
        for col, frame in enumerate(frames):
            draw[:len(positions[frame]), col] = positions[frame]
        frames += [frames[-1]] * (MICRO - len(frames))
        blocks.append((frames, draw))
    return blocks


def noise(positions, seed):
    # The global draw ID is independent of the teacher GPU, block and resume point.
    base = 141 * (2**48) + int(seed) * (2**24)
    if not 0 <= int(seed) < 2**20:
        raise ValueError("Unexpected sampler seed")
    return torch.stack([torch.randn((H,32), generator=torch.Generator().manual_seed(
        base + int(index)), dtype=torch.float32) for index in positions])


def token(ids):
    return hashlib.sha256(ids.astype("<i8",copy=False).tobytes()).hexdigest()


def rows(step, rank):
    if rank not in (0, 1) or step < 0:
        raise ValueError("Two-rank sampler required")
    return torch.arange(step * GLOBAL + rank, (step + 1) * GLOBAL, 2)


def summary(ids):
    blocks = grouped(ids)
    return dict(draws=len(ids), observations=len(set(ids)), schedule_sha=token(ids),
                ranks=[dict(prefix_batches=len(part),
                    teacher_batches=sum(len(v) for _, v in part),
                    entries=sum(int((v>=0).sum()) for _,v in part))
                    for part in [blocks[0::2],blocks[1::2]]])
