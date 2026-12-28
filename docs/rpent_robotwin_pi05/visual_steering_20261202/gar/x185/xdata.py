"""Read the 182 registry without materializing per-window datasets."""
from pathlib import Path
from functools import lru_cache
import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

X = Path(__file__).resolve().parent
G = X.parents[1]
A = X.parent / 'five182'
H = G / 'handoff182'
D = H / 'x185'
POOL = H / 'joint'
T = G / 'train182-joint-32-12'
WEIGHTS = D / 'base'
KIN = D / 'kinematics.npz'
UPSTREAM = '3f16a4b67a1d2675fc1cb0350c6d5617522e452f47359e729d74d76b8aa4835b'
RAW, BASE, NEW = 13460, 20080, 33540
STEPS, BATCH = 120000, 64
read = lambda p: json.loads(p.read_bytes())


def write(path, obj):
    dst = path.with_name(f'.{path.name}.{os.getpid()}')
    dst.write_text(json.dumps(obj, ensure_ascii=False, indent=1))
    dst.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for s in iter(lambda: f.read(4096*1024), b''):
            h.update(s)
    return h.hexdigest()


class FK:
    """Vectorized version of arm183.Chain.compute, pad=0 for endpose."""
    def __init__(self, path=KIN):
        with np.load(path, allow_pickle=False) as kin:
            for k in ('q0', 'anchors', 'axes', 'tip'):
                setattr(self, k, np.stack([kin[f'{i}_{k}'] for i in range(2)]).astype('d'))

    def ee(self, q):
        q = np.asarray(q, dtype='d')
        assert q.shape[-1] == 14
        pose = q.reshape(-1, 2, 7)
        axis = (pose[:, :, :6]-self.q0)[..., None]*self.axes
        runs = Rotation.from_rotvec(axis.reshape(-1, 3)).as_matrix().reshape(-1, 2, 6, 3, 3)
        r = self.tip[:, :3, :3]
        p = self.tip[:, :3, 3]-.12*r[:, :, 0]
        for j in range(5, -1, -1):
            origin = self.anchors[:, j]
            a = runs[:, :, j]
            p = origin + (a @ (p-origin)[..., None])[..., 0]
            r = a @ r
        quat = Rotation.from_matrix(r.reshape(-1, 3, 3)).as_quat().reshape(-1, 2, 4)
        ee = np.concatenate((p, np.roll(quat, 1, axis=2), pose[:, :, 6:7]), 2)
        return ee.reshape(q.shape[:-1]+(16,))


def upstream():
    D.mkdir(exist_ok=True)
    root = Path.home()/'gar183/models/xvla'
    kin = Path('/data2')/Path.home().name/'gar183/caseP1/card5/example-0/kinematics.npz'
    if not KIN.exists():
        shutil.copyfile(kin, KIN)
    assert digest(KIN) == digest(kin)
    WEIGHTS.mkdir(exist_ok=True)
    for f in sorted(root.iterdir()):
        if not f.is_file() or f.name.endswith('.part'):
            continue
        dest = WEIGHTS/f.name
        if not dest.exists():
            tmp = dest.with_suffix(dest.suffix+'.partial')
            shutil.copyfile(f, tmp)
            if f.name == 'model.safetensors':
                assert digest(tmp) == UPSTREAM
            tmp.replace(dest)
        assert dest.stat().st_size == f.stat().st_size
    assert digest(WEIGHTS/'model.safetensors') == UPSTREAM


def prepare():
    from xmodel import encode
    import pyarrow.parquet as pq
    import pool182
    t = time.monotonic()
    if (D/'prepared.json').is_file():
        meta = read(D/'prepared.json')
        assert meta['version']==185 and meta['steps']*meta['batch']==STEPS*BATCH
        assert meta['draws']==digest(D/'draws.npy') and meta['base']==UPSTREAM
        if not (D/'run/latest.json').exists() and not (D/'probe.json').exists():
            # Same draw positions, new optimizer boundaries. No regeneration or resampling.
            meta.update(steps=STEPS,batch=BATCH)
            write(D/'prepared.json',meta)
            print('preserved draws',meta)
            return
    upstream()
    print('base and kinematics ready', time.monotonic()-t)
    fk = FK()
    rows = read(POOL/'dense158/manifest159.json')
    orig = read(T/'mix143.json')['all']
    population = read(POOL/'population.json')
    assert len(orig)+len(rows) == population['episodes'] == 2713
    assert population['starts']-12 == 599683
    # preview=True returns the original sampler with no memory-local reordering.
    ids, tasks, styles, _, _ = pool182.drawing(POOL, rows, BATCH, 'joint', preview=True, probe_steps=STEPS)
    assert not np.any((20068 <= ids) & (ids < BASE))
    assert (np.bincount(tasks) == STEPS*BATCH//5).all()
    np.save(D/'draws.npy', ids)
    print('draws', np.bincount(tasks), np.bincount(styles), time.monotonic()-t)
    size = population['expanded']
    # Columns: source episode index, current RGB row, text index, action start.
    lookup = np.full((size, 4), -1, dtype=np.int32)
    observation = np.zeros((size, 20), 'f4')
    commands, sources, prompts = [], [], {}
    start, count = 0, 0
    valid = np.load(POOL/'lengths.npy')
    def add(source, row, act, state, text, style, duplicate):
        nonlocal count, start
        n = len(row)
        assert act.shape == state.shape == (n, 14)
        assert np.isfinite(act).all() and np.isfinite(state).all()
        control = encode(fk.ee(act))
        inputs = encode(fk.ee(state))
        commands.append(control)
        for d in range(duplicate):
            ix = slice(start+d, start+n*duplicate, duplicate)
            phrase = f'Style: {style}. {text}' if style and not d else text
            j = prompts.setdefault(phrase, len(prompts))
            lookup[ix] = np.column_stack((np.full(n, len(sources)), row, np.full(n, j), count+np.arange(n)))
            observation[ix] = inputs
            assert np.all(valid[ix] == np.minimum(n-np.arange(n), 160))
        start += n*duplicate
        count += n
        sources.append(source)

    for r in orig:
        root = Path(r['root'])
        i = r['episode']
        path = root/'data/chunk-000'/f'episode_{i:06d}.parquet'
        meta = json.loads((root/'meta/episodes.jsonl').read_text().splitlines()[i])
        assert meta['episode_index'] == i
        (a, b), = r['spans']
        tab = pq.read_table(path, columns=['observation.state', 'action'], use_threads=False).slice(a, b-a)
        vec = lambda k: np.asarray(tab[k].to_pylist())
        add(['parquet', str(path)], np.arange(a, b), vec('action'), vec('observation.state'),
            meta['tasks'][0], '', 1)
    assert start == 20068
    lookup[BASE:NEW] = lookup[:RAW]
    observation[BASE:NEW] = observation[:RAW]
    for j, text in enumerate(list(prompts)):
        v = 'Style: normal. '+text
        lookup[BASE:NEW, 2][lookup[BASE:NEW, 2] == j] = prompts.setdefault(v, len(prompts))
    start = NEW
    for r in rows:
        folder = Path(r['folder'])
        q = np.load(folder/'q.npy', mmap_mode='r')
        rows_in_episode = np.asarray(r['starts'])
        assert np.array_equal(rows_in_episode, np.arange(rows_in_episode[0], r['stop']))
        style = r['style'] if r['style'] not in ('follow', 'recovery') else ''
        src = [r['source'], str(folder)]
        add(src, rows_in_episode, q[rows_in_episode+1], q[rows_in_episode], r['text'], style, 1+bool(style))
    assert start == size and count == 599683 and (lookup[ids] >= 0).all()
    np.save(D/'lookup.npy', lookup)
    np.save(D/'proprio.npy', observation)
    np.save(D/'actions.npy', np.concatenate(commands))
    write(D/'sources.json', sources)
    write(D/'prompts.json', list(prompts))
    assert (valid[ids] > 0).all()
    result = dict(version=185, steps=STEPS, batch=BATCH, base=UPSTREAM, episodes=len(sources),
                  active=int(len(np.unique(ids))), draws=digest(D/'draws.npy'), starts=count,
                  mean_valid=float(valid[ids].mean()), by_task=np.bincount(tasks).tolist(),
                  by_category=np.bincount(styles).tolist(), seconds=time.monotonic()-t)
    write(D/'prepared.json', result)
    print('ready', result)


def resize(image):
    from PIL import Image
    return np.asarray(image.resize((224, 224), resample=Image.Resampling.BICUBIC))


class Frames:
    """One frame at a time. Sequential prefill avoids repeatedly loading parquet episodes."""
    def __init__(self):
        self.lookup = np.load(D/'lookup.npy', mmap_mode='r')
        self.sources = read(D/'sources.json')
        self.prompts = read(D/'prompts.json')
        self.source = -1

    def __getitem__(self, index):
        from PIL import Image
        source, row, prompt, _ = self.lookup[index]
        if source != self.source:
            kind, name = self.sources[source]
            p = Path(name)
            if self.source >= 0 and self.kind == 'replayed':
                self.photos.close()
            if kind == 'parquet':
                import pyarrow.parquet as pq
                cams = ['cam_high', 'cam_left_wrist', 'cam_right_wrist']
                self.photos = pq.read_table(p, columns=['observation.images.'+v for v in cams], use_threads=False)
            elif kind == 'replayed':
                self.offsets = np.load(p/'offsets.npy')
                self.photos = (p/'rgb.zst').open('rb',buffering=0)
            else:
                self.photos = np.load(p/'rgb.npy',mmap_mode='r')
            self.kind, self.source = kind, source
        if self.kind == 'parquet':
            import io
            images = [Image.open(io.BytesIO(c[row].as_py()['bytes'])) for c in self.photos.columns]
        else:
            if self.kind == 'replayed':
                from pyarrow import decompress
                start, stop = self.offsets[row:row+2]
                comp = os.pread(self.photos.fileno(), int(stop-start), int(start))
                raw = decompress(comp, decompressed_size=3*240*320*3, codec='zstd')
                rgb = np.frombuffer(raw, np.uint8).reshape(3,240,320,3)
            else:
                rgb = self.photos[row]
            images = [Image.fromarray(view) for view in rgb]
        return np.stack([resize(im) for im in images]), prompt


class Windows:
    def __init__(self):
        self.catalog = np.load(POOL/'catalog.npy',mmap_mode='r')
        self.length = np.load(POOL/'lengths.npy')
        self.starts = np.load(D/'lookup.npy')[:,3].copy()
        self.action = np.load(D/'actions.npy')
        self.state = np.load(D/'proprio.npy')
        self.draws = np.load(D/'draws.npy',mmap_mode='r').reshape(STEPS,2,BATCH//2)

    def batch(self, step, rank):
        from guide182 import choose
        ids = self.draws[step,rank]
        offsets = np.arange(160)[None,:]
        n = self.length[ids,None]
        valid = offsets < n
        mask = choose(np.random.default_rng([182,185,rank,step]), self.catalog[ids], valid)
        index = self.starts[ids,None] + np.minimum(offsets, n-1)
        return ids, self.state[ids], self.action[index], mask[:, :, [0]*9+[2]+[1]*9+[3]], valid
