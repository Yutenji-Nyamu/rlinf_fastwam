"""CPU replay of the candidate 8M-window draw. No change to draw order or model."""
import hashlib
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
import numpy as np


def read(f):
    return json.loads(f.read_bytes())


def replay(a, d):
    sys.path.insert(0, str(a))
    import bigger182, compact182
    config = read(d / 'draws64.json')
    draw = np.load(d / 'draws64.npy', mmap_mode='r')
    assert hashlib.sha256(draw.tobytes()).hexdigest() == config['draw_sha256']
    assert config['batch'] * config['steps'] == len(draw) == 8_000_000
    def stored_hashes(rows, folder):
        with np.load(folder / 'drawer_hashes.npz') as z:
            return {k:z[k] for k in z.files if k != 'stamp'}
    original = compact182.drawer_frames
    try:
        compact182.drawer_frames = stored_hashes
        with redirect_stdout(sys.stderr):
            alias = compact182.aliases(read(d / 'dense158/manifest159.json'),
                a / 'prefix-hashes', read(d / 'population.json')['expanded'], 33540)
    finally:
        compact182.drawer_frames = original
    parts = []
    for i, (lo, hi) in enumerate(zip(config['edges'], config['edges'][1:])):
        folder = d / 'active' / f'64-{i}'
        meta = read(folder / 'map.json')
        assert (meta['part'], meta['lo'], meta['hi']) == (i, lo, hi)
        order, slots, _ = compact182.mapping(draw[64*lo:64*hi], alias)
        assert np.array_equal(order, np.load(folder / 'order.npy'))
        assert np.array_equal(slots, np.load(folder / 'slots.npy'))
        parts.append(alias[order])
    assert sum(map(len, parts)) == config['cache_slots']
    caps=tuple(n for n in (970,1000,1050,1100) if n>=config['max_gib'])
    if not caps: raise ValueError('no requested budget holds one complete segment')
    return dict(draw_sha256=config['draw_sha256'],
                **bigger182.replay(parts, caps=caps))


if __name__ == '__main__':
    code, data, target = map(Path, sys.argv[1:])
    target.write_text(json.dumps(replay(code, data), indent=2) + '\n')
