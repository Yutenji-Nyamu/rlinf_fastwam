"""Open-stage curriculum from the 50 official demonstrations, without touching original manifests."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq


def read(p):return json.loads(p.read_bytes())


def check(B,ev):
    cp=B/'size-ranking-1207/cabinet-priority'
    prev=cp/'iteration75'
    pools={stage:read(prev/stage/'manifest.json')for stage in ('prevent75','placement75','retry75')}
    assert all(v['raw']==pools['prevent75']['raw']for v in pools.values())
    assert pools['prevent75']['critical']==pools['retry75']['critical']
    critical=[]
    for i,v in enumerate(pools['prevent75']['raw']):
        ann=read(cp/f'review-v2/episode_{i:06d}.json')
        op=ann['segments'][1]
        assert op['phase']=='open'
        s,t=op['start'],op['stop']
        assert s<ann['handle']<t<=ann['lift']
        tab=pq.read_table(Path(v['root'])/f'data/chunk-000/episode_{i:06d}.parquet',columns=['observation.state','action'])
        st,act=[np.stack(tab[col].to_pylist())for col in ('observation.state','action')]
        assert len(tab)==ann['frames'] and np.isfinite(act).all() and np.isfinite(st).all()
        critical.append(dict(episode=i,start=s,stop=t,handle=ann['handle'],n=t-s,closed=bool((st[s:t,6]<=.5).all()),max_error=float(abs(st[s+1:t]-act[s:t-1]).max())))
    old=[]
    best=ev/'cabinet-joint93-mix108b-36000-40000-34500-cabinet-train-origin192-v1/formal/A'
    for stage,pool in pools.items():
        for i,v in enumerate(pool['recovery']):
            root=Path(v['root'])
            ann=read(root/f'annotations/episode_{i:06d}.json')
            seed=ann['seed']
            a,b=v['spans'][0]
            row=dict(stage=stage,episode=i,seed=seed,start=a,end=b)
            if seed in [70,819,892,964]:
                tab=pq.read_table(root/f'data/chunk-000/episode_{i:06d}.parquet',columns=['observation.state','action'])
                st,act=[np.stack(tab[col].to_pylist())for col in ('observation.state','action')]
                cut={70:37,964:37,819:51,892:135}[seed]
                d=best/f'seed-{seed}'
                pieces=[]
                for c in map(json.loads,(d/'chunks.jsonl').read_text().splitlines()):
                    start,stop=c['start'],c['end']
                    if start>=cut:break
                    with np.load(d/f'input-{start:04}.npz')as f:pieces.append(f['actions'][:stop-start])
                actual=np.vstack(pieces)[:cut].astype(np.float32)
                diff=np.max(abs(actual-act[:cut]),axis=1)
                first=np.flatnonzero(diff>0)
                row.update(best_cut=cut,matched_steps=int(first[0])if len(first)else cut,max_delta=float(diff.max()),prefix_sha256=hashlib.sha256(np.ascontiguousarray(act[:cut],dtype=np.float32).tobytes()).hexdigest(),grip_before=round(float(st[a,6]),5),grip_after16=round(float(act[a+15,6]),5))
                if seed==819:
                    import io
                    from PIL import Image
                    tab=pq.read_table(root/f'data/chunk-000/episode_{i:06d}.parquet',
                                      columns=['observation.images.cam_high','observation.images.cam_left_wrist','observation.images.cam_right_wrist'])
                    def decode(c):
                        return np.asarray(Image.open(io.BytesIO(tab['observation.images.cam_'+c][cut].as_py()['bytes'])))
                    with np.load(d/f'input-{cut:04}.npz') as f:
                        row['frame_shapes']=[list(f['head'].shape),list(f['wrists'].shape),list(decode('high').shape)]
                        row['match_head']=bool(np.array_equal(decode('high'),f['head']))
                        row['match_wrists']=bool(np.array_equal(np.stack([decode('left_wrist'),decode('right_wrist')]),f['wrists']))
                        row['match_state']=bool(np.array_equal(st[cut],f['state'].astype(np.float32)))
                        row['state_shapes']=[list(st[cut].shape),list(f['state'].shape)]
                        row['old_first16_apertures']=[round(float(v),4) for v in act[cut:cut+16,6]]
            old.append(row)
    return dict(critical=critical,old=old,lengths=[v['spans'][0][1]for v in pools['prevent75']['raw']],
                left_critical=[dict(scene=v['scene'],spans=v['spans'])for v in pools['prevent75']['critical']])


if __name__=='__main__':
    print(json.dumps(check(*map(Path,sys.argv[1:3]))))
