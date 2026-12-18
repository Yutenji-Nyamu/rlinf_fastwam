"""Inspect training representation and first-action sampling without loading a model."""
import json,sys
from pathlib import Path
from collections import Counter
import numpy as np
import yaml
import pyarrow.parquet as pq
from size_pools import PoolWindows


def assess(root,ev,job):
    cfg=[yaml.safe_load(f.read_bytes())['actor'] for f in sorted((job/'launches').glob('*/size_ranking.yaml'))]
    assert len({(a['seed'],a['global_batch_size']) for a in cfg})==1
    seed,width=cfg[0]['seed'],cfg[0]['global_batch_size']
    pool=json.loads((root/'iteration75/prevent75/manifest.json').read_bytes())
    assert pool==json.loads((job/'windows.json').read_bytes()) and width==32
    row=pool['recovery'][1]
    meta=json.loads((Path(row['root'])/'annotations/episode_000001.json').read_bytes())
    assert meta['seed']==819 and row['spans']==[[51,262]]
    tab=pq.read_table(Path(row['root'])/'data/chunk-000/episode_000001.parquet',columns=['action'])
    teacher=np.stack(tab['action'].to_pylist())
    results=[]
    for tag in ('best-34500','early-36000','final-40000'):
        d=ev/f'cabinet-prevent75-{tag}-cabinet-train-origin192-v1/formal/A/seed-819'
        route=next(c for c in map(json.loads,(d/'chunks.jsonl').read_bytes().splitlines())if c['start']==51)
        assert route['route']==['prevent','task']
        with np.load(d/'input-0051.npz') as f:
            action=f['actions']
            state=f['state']
        with np.load(d/'scorer.npz')as f:
            h=f['step_xyz_tcp_grip_qpos']
        discrepancy=np.abs(action[:16]-teacher[51:67])
        shift=np.linalg.norm(h[51:67,1:3]-h[50,1:3],axis=1)*1000
        arm=np.rad2deg(discrepancy[:,:6])
        results.append(dict(ckpt=tag,noise=int(route['noise_seed']),start_aperture=float(state[6]),
                            arm_max_deg=np.round(arm.max(1),4).tolist(),joint_error_deg=np.round(arm[:3],5).tolist(),
                            lateral_mm=np.round(shift[:4],3).tolist(),max_shift_mm=round(float(shift.max()),3),
                            aperture=np.round(action[:3,6],4).tolist()))
    counts=Counter()
    carry=Counter()
    virtual=Counter()
    ds=PoolWindows(pool,{},seed,0,34500)
    for i in range(1,len(ds),2):
        kind,v,t,n=ds.locate(i)
        assert kind=='recovery'
        if v['scene']==row['scene']:
            counts[t]+=1
            # Independent analytical counterfactual only; keep the same episode and update IDs.
            rng=np.random.default_rng([seed,i,112])
            virtual_start=int(rng.integers(211+49))-49
            virtual[51+virtual_start]+=1
            j=max(0,virtual_start)
            carry[51+j]+=1
    exposure=[sum(v for t,v in counts.items() if t<=k<t+50) for k in range(51,262)]
    alternative=[sum(v for t,v in carry.items() if t<=k<t+50) for k in range(51,262)]
    partial=[sum(v for t,v in virtual.items()if t<=k<t+50)for k in range(51,262)]
    return dict(seed=seed,width=width,partial=partial,alternative=alternative,draws=sum(counts.values()),first=counts[51],per_action=exposure,
                peak=max(exposure),last=exposure[-1],ckpts=results)


if __name__=='__main__':
    print(json.dumps(assess(*map(Path,sys.argv[1:4]))))
