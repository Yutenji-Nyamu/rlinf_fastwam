"""Verify reconstructed drawer RGB for the entire panel, without reusing actions or scores.

Read the earlier run as a camera cache. Decide each hit by the current state and
past trajectory before reading target pixels. Fallbacks from sim_rt102_render.
Run with the same camera settings, assets and bank as sim_rt99_prefix.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from sim_rt99_prefix import BANK, read, twin, views


def audit(panel, evaluation, fallback):
    seeds = read(panel)['seeds']
    assert len(set(seeds)) == len(seeds) == 192
    old, new = [evaluation/f'cabinet-placement75-{tag}-{BANK}'/'formal/A'
                for tag in ('route-only-44500', 'final-25000')]
    out = dict(episodes=len(seeds), calls=0, cached=0, misses={}, native_draws=0)
    actual, expected = hashlib.sha256(), hashlib.sha256()
    for seed in seeds:
        cache = twin(old, seed)
        folder = new/f'seed-{seed}'
        init = read(folder/'initial.json')
        fields = ('seed','task','camera','tcp','initial_qpos','xyz')
        key = hashlib.sha256(json.dumps({k:init[k] for k in fields}, sort_keys=True).encode())
        with np.load(folder/'scorer.npz') as f:
            progress = f['step_xyz_tcp_grip_qpos']
        rows = list(map(json.loads,(folder/'chunks.jsonl').read_bytes().splitlines()))
        steps = []
        prev = 0
        for r in rows:
            t, end = r['start'], r['end']
            assert t == prev
            with np.load(folder/f'input-{t:04d}.npz') as f:
                key.update(np.asarray(t, dtype=np.int64).tobytes())
                key.update(f['state'].tobytes())
                hit = cache.get(key.digest())
                if hit is not None:
                    stamp, observed = hit
                    assert stamp == t and not steps
                    out['cached'] += 1
                else:
                    steps.append(t)
                    with np.load(fallback/f'{seed}-full.npz') as native:
                        observed = views(native[str(t)])
                # Target and current actions only accessed after choosing the source.
                assert np.array_equal(f['model_head'], f['head'])
                target = views([f['head'], *f['wrists']])
                assert observed == target, (seed, t)
                actual.update(b''.join(observed))
                expected.update(b''.join(target))
                key.update(f['actions'][:end-t].tobytes())
                key.update(progress[t:end].tobytes())
            prev = end
            out['calls'] += 1
        if steps:
            out['misses'][seed] = steps
            out['native_draws'] += len(rows)
    assert actual.digest() == expected.digest()
    out.update(raw_views=3*out['calls'], resized_views=3*out['calls'],
               reconstructed_sha256=actual.hexdigest(), reference_sha256=expected.hexdigest())
    return out


if __name__ == '__main__':
    print(json.dumps(audit(*map(Path, sys.argv[1:]))))
