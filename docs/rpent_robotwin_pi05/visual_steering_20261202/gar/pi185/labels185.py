"""Read-only, CPU, physical-frame targets for GAR 185. No CUDA/model import.

GAR185_LABELS: folder of encode185 keys-*.safetensors (default joint185/labels)
GAR185_LABELS_PARTIAL=1: test available files only; missing slots are invisible
GAR185_LABELS_WARM=1: sequentially fault mapped pages into the shared page cache
GAR185_HOME: optional handoff182 path override

reader = open_reader(cfg, rank)
out = reader(draw_ids)  # actual expanded dataset row IDs, not prefix slots
out = reader(draw_ids, future_mask=valid_branches)  # True permits future labels
"""
import json
import os
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

if __package__:
    from .physical185 import build, H
    from .fk185 import collaboration
else:
    from physical185 import build, H
    from fk185 import collaboration


class Reader:
    def __init__(self, home, root, partial=False, warm=False):
        self.bridge = build(home)
        rows = json.loads((home/'joint185/dense158/manifest159.json').read_bytes())
        # The first 108 are original drawer parquet episodes without cooperation labels.
        self.spans = np.asarray([(0, 0)]*108 + [collaboration(r) for r in rows], dtype=np.int64)
        self.slot = np.full(len(self.bridge.frame), -1, dtype=np.int32)
        self.parts = []
        self.metadata = None
        for path in sorted(root.glob('keys-*-*.safetensors')):
            a, b = self.bridge.verify_shard(path)
            if np.any(self.slot[a:b] != -1):
                raise ValueError(f'overlapping labels in {path}')
            with safe_open(str(path), framework='pt', device='cpu') as z:
                meta = z.metadata() or {}
                if meta.get('views') != 'head,left,right' or meta.get('grid') != '4x4 row-major':
                    raise ValueError(f'wrong camera/patch order in {path}')
                # safetensors maps the CPU storage. Views retain that mapping after close.
                data = z.get_tensor('feature')
                if data.dtype not in (torch.float16, torch.bfloat16):
                    raise TypeError(f'unexpected storage precision in {path}')
                if self.metadata is None:
                    self.metadata, self.dtype = meta, data.dtype
                if self.metadata != meta or self.dtype != data.dtype:
                    raise ValueError(f'mixed label format, weights or sources in {path}')
            self.slot[a:b] = len(self.parts)
            self.parts.append((a, data))
        if not self.parts:
            raise FileNotFoundError(f'no encode185 shards under {root}')
        if not partial and (self.slot < 0).any():
            raise ValueError(f'missing {np.count_nonzero(self.slot < 0)} physical keys under {root}')
        if warm:
            # One scalar per 4 KiB page. Do not allocate another copy of the whole pool.
            for _, data in self.parts:
                data.view(torch.int16).numpy().reshape(-1)[::2048].sum(dtype=np.int64)

    def __call__(self, keys, future_mask=None):
        ids = self.bridge.keys(keys)
        if ids.ndim != 2 or (ids[:, 0] < 0).any():
            raise ValueError('expected a vector of valid loader draw IDs')
        current = ids[:, 0]
        n = len(ids)
        which = self.slot[np.maximum(ids, 0)]
        valid = (ids >= 0) & (which >= 0)
        if future_mask is not None:
            # External ambiguity policy, per example [B] or per future [B,4].
            m = np.asarray(future_mask, dtype=bool)
            if m.shape not in ((n,), (n, 4)):
                raise ValueError('future_mask must have shape [B] or [B,4]')
            valid[:, 1:] &= m[:, None] if m.ndim == 1 else m
        feat = torch.zeros((n, 5, 3, 16, 2048), dtype=self.dtype, device='cpu')
        for i, j in zip(*np.nonzero(valid)):
            a, data = self.parts[which[i, j]]
            feat[i, j].copy_(data[int(ids[i, j])-a])
        return dict(start=torch.from_numpy(self.bridge.frame[current]),
                    spans=torch.from_numpy(self.spans[self.bridge.episode[current]]),
                    features=feat,
                    visible=torch.from_numpy(valid)[:, :, None, None].expand(n, 5, 3, 16).contiguous())


def open_reader(cfg, rank):
    """Both ranks read the same mapped files. The caller supplies rank-local IDs."""
    home = Path(os.environ.get('GAR185_HOME', H))
    return Reader(home, Path(os.environ.get('GAR185_LABELS', home/'joint185/labels')),
                  partial=os.environ.get('GAR185_LABELS_PARTIAL') == '1',
                  warm=os.environ.get('GAR185_LABELS_WARM') == '1')


if __name__ == '__main__':
    # Works with trial-5 or trial-6 in partial mode as well as a full production folder.
    r = open_reader(None, 0)
    ids = np.flatnonzero((r.bridge.current >= 0) & (r.slot[np.maximum(r.bridge.current, 0)] >= 0))
    chosen = ids[np.linspace(0, len(ids)-1, 16, dtype=int)]
    out = r(chosen)
    mask = r(chosen, np.zeros(len(chosen), dtype=bool))
    assert out['visible'][:, 0].all() and not mask['visible'][:, 1:].any()
    assert torch.equal(out['features'][:, 0], mask['features'][:, 0])
    assert torch.isfinite(out['features']).all()
    assert not out['features'][~out['visible']].count_nonzero()
    print(dict(shards=len(r.parts), frames=int((r.slot>=0).sum()), dtype=str(r.dtype),
               valid=out['visible'][:, :, 0, 0].sum(0).tolist(), shape=list(out['features'].shape)))
