"""Read-only triplets for GAR 185. Keys are physical frame IDs, never prompt IDs.
Run: python -B source185.py --pool all --task 0 --limit 2
Use batches() for precomputation. RGB uint8 [B,3,224,224,3], head/left/right.
K,E are OpenCV per triplet or both None. Do not request pose conditioning for None.
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
read = lambda p: json.loads(p.read_bytes())


def cameras(kind, path, frames, measured=None):
    """Optional drawer sidecar: source (exact path), frames, measured_tcp [N,2,7] xyz+wxyz.
    Sidecars must come from synchronized robot measurements after replay verification.
    """
    if kind == 'official':
        with np.load(path/'cameras.npz') as z:
            def stack(key):
                return np.stack([z[f'{c}_camera_{key}_cv'][frames] for c in ('head','left','right')], 1)
            k, e, tag = stack('intrinsic'), stack('extrinsic'), 'cameras'
    elif kind == 'replayed':
        with np.load(path/'execution.npz') as z:
            k = np.repeat(z['intrinsic'][None], len(frames), axis=0)
            e, tag = z['extrinsic'][frames], 'execution'
    elif kind in ('drawer','parquet'):
        if measured is None or not measured.is_file():
            return None, None, 'unavailable'
        from calibrate_drawer import frames as reconstruct
        with np.load(measured, allow_pickle=False) as z:
            assert str(z['source'].item()) == str(path)
            assert np.array_equal(z['frames'], frames)
            tcp = z['measured_tcp']
        assert np.allclose(np.linalg.norm(tcp[...,3:],axis=-1), 1, atol=1e-4)
        k,e,valid = reconstruct(read(HERE/'calibrate_drawer.json')['calibration'], len(frames), tcp)
        assert valid.all()
        tag = 'measured_tcp'
    else:
        raise ValueError(kind)
    assert k.shape == (len(frames),3,3,3) and e.shape == (len(frames),3,3,4)
    assert np.isfinite(k).all() and np.isfinite(e).all()
    k = k.astype('f')
    k[...,0,:] *= 224/320
    k[...,1,:] *= 224/240
    return k, e.astype('f'), tag


def batches(pool='base', calibration='available', batch=16, task=None, start=0, stop=None, measured=None):
    """base=182, recovery=admitted 185 only, all=both. [start, stop) uses global keys.
    available keeps RGB when K/E are missing, required filters these out, none disables K/E.
    Optional measured directory has episode-000000.npz etc., indexed by source episode.
    """
    sys.path[:0] = [str(HERE), str(HERE.parent/'x185')]
    from xdata import Frames,H
    if batch < 1 or pool not in ('base','recovery','all') or calibration not in ('available','required','none'):
        raise ValueError((batch,pool,calibration))
    source = Frames()
    ids = np.load(H/'pi185/physical.npy')
    lookup = source.lookup[ids]
    assert np.array_equal(lookup[:,3], np.arange(len(ids)))
    rows = read(H/'joint/dense158/manifest159.json')
    base = len(source.sources)
    assert base == len(rows)+108 and len(ids)==599683
    tasks = [0]*108 + [r['t'] for r in rows]
    if pool != 'base':
        # Append only the approved suffixes. Frame t has its original pre-action pose and pixels.
        extra = read(H/'recovery185/pi185-candidate.json')['items']
        for r in extra:
            assert r['source']=='replayed' and r['success'] and r['stable']
            assert r['starts']==list(range(r['cut'], r['n']))
            tasks.append(r['t'])
            source.sources.append([r['source'], r['folder']])
        lookup = np.concatenate([lookup]+[np.column_stack((np.full(len(r['starts']),base+i), r['starts'],
            np.full(len(r['starts']),-1),np.full(len(r['starts']),-1))) for i,r in enumerate(extra)])
    source.lookup = lookup
    ends = np.cumsum(np.bincount(lookup[:,0], minlength=len(tasks)))
    assert np.all(np.diff(lookup[:,0])>=0) and len(ends)==len(tasks)
    try:
        for ep, (kind,name) in enumerate(source.sources):
            if pool=='recovery' and ep<base or task is not None and task!=tasks[ep]:
                continue
            a, b = int(ends[ep-1]) if ep else 0, int(ends[ep])
            lo, hi = max(start,a), min(b,stop) if stop is not None else b
            if lo>=hi: continue
            frames = lookup[a:b,1]
            assert (np.diff(frames)==1).all()
            k,e,tag = None,None,'disabled'
            if calibration!='none':
                side = None if measured is None else Path(measured)/f'episode-{ep:06d}.npz'
                k,e,tag = cameras(kind, Path(name), frames, side)
                if k is None and calibration=='required': continue
            for i in range(lo,hi,batch):
                j = min(hi,i+batch)
                rgb = np.stack([source[ix][0] for ix in range(i,j)])
                assert rgb.dtype==np.uint8 and rgb.shape==(j-i,3,224,224,3)
                yield dict(keys=np.arange(i,j), task=tasks[ep], episode=ep, kind=kind,
                           frames=frames[i-a:j-a], rgb=rgb, calibration=tag,
                           K=None if k is None else k[i-a:j-a], E=None if e is None else e[i-a:j-a])
    finally:
        if source.source>=0 and source.kind=='replayed': source.photos.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pool',default='base',choices=['base','recovery','all'])
    p.add_argument('--calibration',default='available',choices=['available','required','none'])
    p.add_argument('--measured',type=Path)
    p.add_argument('--task',type=int,choices=range(5))
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--limit',type=int,default=1,help='inspect at most N batches, 0 for all')
    cfg=vars(p.parse_args())
    limit=cfg.pop('limit')
    for i,b in enumerate(batches(**cfg),1):
        print(b['episode'], b['kind'], b['calibration'], b['keys'][[0,-1]], b['frames'][[0,-1]], b['rgb'].shape)
        if limit and i>=limit: break
