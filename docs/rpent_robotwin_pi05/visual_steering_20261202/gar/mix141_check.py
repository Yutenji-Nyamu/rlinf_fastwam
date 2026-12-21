"""CPU check with real action files. Run in the OpenPI env with 'training' on PYTHONPATH."""
from collections import Counter
from pathlib import Path
import json
import sys
import numpy as np
import pyarrow.parquet as pq
import torch
from openpi import transforms
from openpi.shared import normalize
from label114 import draw_mask
from pool140_index import window
from size_pools import PoolWindows
from mix141 import Mixed,records,transformed,POOLS


def verify(jobs,annotations=None,*,loader=False):
    assert not torch.cuda.is_available()
    torch.set_num_threads(1)
    rows,norm=records(jobs,annotations)
    assert not any(norm[k]for k in ('adapt_to_pi','extra_delta_transform','use_quantile_norm'))
    normer=transforms.Normalize(normalize.load(Path(norm['norm_stats_path']).parent),use_quantiles=False)
    datasets={r['root']:None for r in rows}
    if loader:
        from omegaconf import OmegaConf
        model=OmegaConf.load(max((jobs/'gar117-guided').glob('launches/*/resolved.yaml'))).actor.model
        datasets=transformed(rows,model)
    sample=Mixed(rows,datasets,42,0,1000)
    report={p:Counter() for p in ('raw',*POOLS)}
    offsets=Counter()
    tails=[]
    keys_checked=set()
    for row in rows:
        p,i=row['pool'],row['episode']
        (a,b),=row['spans']
        assert row['offset']==offsets[row['root']]
        idx=(sample.vision_root_ids[row['root']]<<40)+row['offset']
        t=pq.ParquetFile(Path(row['root'])/f'data/chunk-000/episode_{i:06d}.parquet')
        v=t.read(columns=['action','observation.state'],use_threads=False)
        y,state=(np.asarray(v[c].to_pylist(),np.float32)for c in ('action','observation.state'))
        n=len(y)
        assert 0<=a<b<=n and np.array_equal(state[a+1:b],y[a:b-1])
        assert np.isfinite(state).all() and np.isfinite(y).all()
        offsets[row['root']]+=n
        u=normer({'actions':y})['actions'].astype(np.float32)
        starts=np.arange(a,b)
        r=report[p]
        r.update(episodes=1,frames=n,prefix=row.get('prefix',0),withdraw=a-row.get('prefix',0),starts=b-a,
                 tail=n-b,h50=max(0,b-a-49),marks=13 if p=='raw'else len(row['events']))
        if b<n:
            assert np.array_equal(y[b-1:-1],state[b:])
            tails.append([p,i,b,n,n-b])
            try:sample.prepare(np.zeros((1,50,32),np.float32),[idx+b],0,0)
            except ValueError:pass
            else:raise AssertionError('Tail accepted')
        keys=idx+starts
        assert not set(keys)&keys_checked
        keys_checked.update(keys)
        raw=np.minimum(starts[:,None]+np.arange(50),n-1)
        real=np.minimum(raw,b-1)
        actions=np.pad(u[raw],((0,0),(0,0),(0,18)))
        if loader:
            for j in sorted(set([0,len(starts)-1])):
                item=datasets[row['root']][row['offset']+int(starts[j])]
                end=min(50,b-int(starts[j]))
                assert np.array_equal(np.asarray(item['actions'],np.float32)[:end],actions[j,:end])
                r.update(loader_probes=1)
        # Poison deliberately: no value after the handoff can appear in input, guide or answer.
        expected=starts[:,None]+np.arange(50)<b
        actions[~expected]=np.nan
        last=None
        for k in range(5):
            answer,known,valid,goals=sample.prepare(actions,keys,0,0,budget=k)
            m,ok,q=known.numpy(),valid.numpy(),goals.numpy()
            assert np.array_equal(answer.numpy()[...,:14],u[real])and not answer[...,14:].any()
            assert np.array_equal(expected,ok) and not m[~ok].any() and not q[~m].any()
            assert np.array_equal(q[m],u[real][m])and np.isfinite(q).all()
            assert last is None or not(last&~m).any()
            if p=='raw':
                assert np.array_equal(draw_mask(row['events'],starts,k),m)
            else:
                ref=dict(row,targets=row['events'],span=(a,b))
                for j,start in enumerate(starts):
                    out,bits,visible=window(ref,u,start,k)
                    assert np.array_equal(m[j],bits)and np.array_equal(q[j],out)and np.array_equal(visible,ok[j])
            last=m
            r.update(budget_checks=len(keys),known_scalars=int(m.sum()),masked_steps=int((~ok).sum()))
        r.update(windows_with_goal=int(last.any((1,2)).sum()))
    assert len(keys_checked)==len(sample.priority)==18823
    assert len(tails)==28 and sum(x[-1] for x in tails)==1729
    # Compare the old official-only RNG at the exact same B32 positions, including resume.
    old=PoolWindows({'raw':sample.normal},datasets,42,13,48,32,True)
    hold=Mixed(rows,datasets,42,13,48,recovery_fraction=0)
    resumed=Mixed(rows,datasets,42,13,48)
    for j in range(len(old)):
        assert old.locate(j)==hold.locate(j)
        assert sample.locate(13*32+j)==resumed.locate(j)
    batches=[]
    if loader:
        for rank in range(2):
            obs,x,m,ok,goals,ids=next(resumed.batches(rank))
            assert len(obs.images)==3 and all(len(t)==16 for t in obs.images.values())
            assert x.shape==(16,50,32) and torch.equal(x[...,:14][m],goals[m])
            assert not goals[~m].any() and not m[~ok].any()
            pools=Counter()
            for j in range(16):
                _,r,t,length=resumed.locate(2*j+rank)
                key=(sample.vision_root_ids[r['root']]<<40)+r['offset']+t
                assert key==int(ids[j]) and length==int(ok[j].sum())
                pools.update([r['pool']])
            batches.append(dict(rank=rank,pools=pools,known=int(m.sum()),valid_steps=int(ok.sum())))
    return dict(sources=len(datasets),pools=report,total=sum(report.values(),Counter()),batches=batches,
                tails=tails,comparison_draws=len(old),loader=loader,
                tail_columns=['pool','episode','stop_exclusive','length','tail_count'])


if __name__=='__main__':
    print(json.dumps(verify(Path(sys.argv[1]),loader='--loader'in sys.argv)))
