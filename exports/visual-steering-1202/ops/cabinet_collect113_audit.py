"""Read every source frame back from LeRobot after pack. Run on the pi05 Python, CPU only."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from cabinet_collect113 import BASE, CP, OPS, ROOT, CAM, read
from build_visual_pair import decode_image
from cabinet_pools112 import verify_episode


def audit(phase):
    dest=ROOT/(phase+'113')
    manifest=read(dest/'manifest.json')
    spec=read(OPS/'cases112-pools.json')[phase]
    base=read(BASE)
    assert manifest['raw']==base['raw']
    if phase=='prevent':
        assert manifest['critical']==base['critical']
    else:
        assert len(manifest['critical'])==50
        for i,(row,src) in enumerate(zip(manifest['critical'],base['raw'])):
            part=read(CP/f'review-v2/episode_{i:06d}.json')['segments'][1]
            assert row==dict(src,spans=[[part['start'],part['stop']]])
    samples=[]
    total=0
    for i,row in enumerate(manifest['recovery']):
        root=Path(row['root'])
        ann=read(root/f'annotations/episode_{i:06d}.json')
        seed=ann['seed']
        assert row['offset']==total and row['spans']==ann['spans'] and seed!=892
        previous=i<spec['previous']
        if previous:
            assert row==dict(base['recovery'][i],root=str(root))
            src=BASE.parent/f'seed-{seed}'/ann['source']
        else:
            case=dest/f'seed-{seed}'
            src=case/read(case/'chosen.json')['directory']
        log=read(src/'success.json')
        assert log['seed']==seed and log['native_success'] and log['max_state_error']<1e-5
        a,b=row['spans'][0]
        n=log['stop']
        tab=pq.read_table(root/f'data/chunk-000/episode_{i:06d}.parquet',use_threads=False)
        assert len(tab)==n and tab['index'].to_pylist()==list(range(total,total+n))
        state,act=[np.asarray(tab[k].to_pylist(),dtype=np.float32) for k in ('observation.state','action')]
        if not previous:
            s=spec['collect'][i-spec['previous']]
            assert s['seed']==seed and s['trace']==ann['source']
            verify_episode(s,act,log)
        assert np.array_equal(act[a:-1],state[a+1:])
        digest=hashlib.sha256(act[a:b].tobytes()).hexdigest()
        assert not any(digest==v['digest'] for v in samples)
        for t in range(n):
            k='prefix_replay' if t<log['prefix'] else 'teacher'
            with np.load(src/'native_steps'/k/f'step-{t:06d}.npz') as native:
                assert np.array_equal(native['qpos_target14'].astype(np.float32),state[t])
                assert np.array_equal(native['action14'].astype(np.float32),act[t])
                for camera,col in CAM.items():
                    rgb=decode_image(tab[col][t].as_py(),root)
                    assert np.array_equal(native[camera],rgb),(seed,t,camera)
        total+=n
        samples.append(dict(episode=i,seed=seed,previous=previous,length=n,span=[a,b],digest=digest))
    assert total==read(dest/'collection.json')['frames']
    return dict(phase=phase,frames=total,identical_rgb=total*3,episodes=samples)


if __name__=='__main__':
    import json
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase',choices=['prevent','reopen'])
    args=parser.parse_args()
    if not __debug__:
        raise RuntimeError('Requires checks enabled')
    print(json.dumps([audit(p) for p in ([args.phase] if args.phase else ['prevent','reopen'])]))
