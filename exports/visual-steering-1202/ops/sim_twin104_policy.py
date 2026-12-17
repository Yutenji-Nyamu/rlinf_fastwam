"""Policy A/B for downsampled vs shape-preserving links in the CPU SpatialRT adapter."""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from sim_closed86 import device, error, inputs, reference_data, task_model
from sim_live79 import setting, ROOT
from sim_cpu79 import save


def main(dest, mode):
    assert dest.resolve() == (ROOT/'twin104').resolve()
    assert mode in ('check','policy')
    samples = []
    manifest = json.loads((dest/'geometry.json').read_bytes())
    for (seed, j), obs in reference_data().items():
        if j == 0:
            frames = {name:np.load(dest/f'{seed}-{name}.npy') for name in ('current','material','same','qem','arms')}
            continue
        views = {'native':obs['rgb']}
        for name, sequence in frames.items():
            im = sequence[j-1]
            ref = manifest['rgb'][str(seed)][name][j-1]
            assert ref['step'] == 50*j
            assert im.dtype == np.uint8 and im.shape == obs['rgb'].shape
            assert np.array_equal(np.abs(im.astype('f')-obs['rgb']).mean((1,2,3)), ref['mae'])
            views[name] = im
        samples.append((seed, j, obs, views))
    assert len(samples)==74
    print(len(samples), task_model().name, list(samples[0][-1]), flush=True)
    if mode == 'check':
        return
    assert device() == 5
    import cabinet_policy73
    service = cabinet_policy73.policy(False)(task_model(),Path(setting('--pi05-rlinf-repo')),0,16,15,dest/'requests104.jsonl')
    try:
        rows = []
        for i in range(0,len(samples),16):
            group = samples[i:i+16]
            records = [dict(seed=k,step=j*50) for k,j,obs,pics in group]
            for method in group[0][-1]:
                batch = [inputs(k,j+1,pics[method],obs['state'],obs['label']) for k,j,obs,pics in group]
                pred = service._predict_group(batch)
                assert len(pred)==len(group)
                for item,row,request in zip(group,records,pred):
                    row[method] = error(request['action'],item[2]['action'])
                    if method == 'native':
                        assert row[method]['exact'], row
            rows.extend(records)
            save(dest/'policy104.json', rows)
            print('paired',len(rows),flush=True)
        print({k:np.mean([x[k]['degrees']for x in rows])for k in samples[0][-1]},flush=True)
    finally:
        service.close()


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2])
