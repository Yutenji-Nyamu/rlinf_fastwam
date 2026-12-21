"""Export command, observation, and plan arrays without copying any images or model data."""
import base64
import io
import json
from pathlib import Path
import sys
import numpy as np
import pyarrow.parquet as pq


def read(p):
    return json.loads(p.read_bytes())


def pack(root, manifest):
    demos = Path(next(d['canonical_root'] for d in read(manifest)['sources'] if d['name']=='put_object_cabinet'))
    a = {}
    for i in range(50):
        f = demos / f"data/chunk-000/episode_{i:06d}.parquet"
        s,u = (np.stack(x.to_pylist()) for x in pq.read_table(f,columns=['observation.state','action'],use_threads=False).columns)
        assert np.array_equal(s[1:],u[:-1])
        a['e'+str(i)] = np.vstack((s[0],u)).astype('f')
    base = root/'guided-selection'
    info = {}
    for spec in read(base/'candidates.json'):
        k = spec['budget']
        if spec['step'] != 44000: continue
        p = base/'rollouts'/spec['label']/'formal/A'
        for d in sorted(p.glob('seed-*')):
            seed = d.name[5:]
            if k not in (0,4) and int(seed) not in (553,1519,563,1258,1873,61,1008,1176,281,1692): continue
            key = seed+'_'+str(k)
            m = read(d/'initial.json')
            if 'camera' not in info: info['camera'] = m['camera']
            assert info['camera']==m['camera']
            with np.load(d/'scorer.npz',allow_pickle=False) as f:
                a[key] = f['step_xyz_tcp_grip_qpos'][:300].astype('f')
            chunks = list(map(json.loads,(d/'chunks.jsonl').read_bytes().splitlines()))
            goals = [[c['start']+t['slot'], t['role'],t['values']] for c in chunks for t in c['gar']['goals']]
            info[key] = dict(origin=m['xyz'],tcp=m['tcp'],q=m['initial_qpos'],goals=goals,
                             win=read(d/'result.json')['native_success'])
            if int(seed) in (553,1519,563,1258,1873,61,1008,1176,281,1692,514,859,889,679,1471,1805):
                cmd = []
                for c in chunks:
                    if c['start']>=300: break
                    with np.load(d/f"input-{c['start']:04}.npz",allow_pickle=False) as f:
                        cmd.append(f['actions'][:50,:14])
                a['u'+key] = np.vstack(cmd).astype('f')
    z = io.BytesIO()
    np.savez_compressed(z,meta=json.dumps(info), **a)
    return base64.b64encode(z.getvalue()).decode('ascii')


if __name__=='__main__':
    print(pack(Path(sys.argv[1]),Path(sys.argv[2])))
