"""Read back the three drawer pools and compare the recovery tensors with the original recordings."""
from pathlib import Path
import sys, io, json, hashlib, collections
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

B=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(B/'training'))
from size_pools import PoolWindows
base=B/'size-ranking-1207/cabinet-priority'
out=base/'iteration75'
cams={'head':'observation.images.cam_high','left_wrist':'observation.images.cam_left_wrist','right_wrist':'observation.images.cam_right_wrist'}
def read(x):return json.loads(x.read_bytes())

def audit(stage):
    path=out/stage
    pool=read(path/'manifest.json')
    source=base/('recenter-v1' if stage=='placement75' else 'regrasp-v1')
    old=read(source/'clean-pools.json')
    assert all(pool[tag]==old[tag] for tag in ('raw','critical'))
    critical=read(source/'expert-cuts.json') if stage=='placement75' else read(source/'critical-audit.json')['windows']
    rows=list(zip(pool['raw'],pool['critical'],critical,strict=True))
    assert len(rows)==50
    offset=0
    for i,(r,c,d) in enumerate(rows):
        assert r['offset']==c['offset']==offset and r['root']==c['root']
        tab=pq.read_table(Path(r['root'])/f'data/chunk-000/episode_{i:06d}.parquet',columns=['observation.state','action'])
        assert r['spans']==[[0,len(tab)]] and c['spans']==d['spans'] and d['episode']==i
        assert all(0<=a<b<=len(tab) for a,b in c['spans'])
        if stage=='placement75':assert c['spans'][0][0]<d['release']<c['spans'][0][1]
        else:assert c['spans'][0][0]<d['close']<c['spans'][0][1] and c['spans'][1][0]<=d['lift']<c['spans'][1][1]
        offset+=len(tab)
    draw=[]
    for pos in [0,500,read(out/'request.json')['steps'][stage]-3]:
        ds=PoolWindows(pool,{},123,pos,pos+3)
        counts=collections.Counter()
        for i in range(96):
            tag,r,b,n=ds.locate(i)
            assert 1<=n<=50 and any(left<=b and b+n<=end for left,end in r['spans'])
            counts[tag]+=1
        assert counts=={'raw':16,'critical':32,'recovery':48}
        draw.append(counts)
    before=0 if stage=='prevent75' else len(read(source/'manifest.json')['recovery'])
    target=read(path/'collection.json')
    shots=[]
    samples=[]
    starts=0
    for i,v in enumerate(pool['recovery']):
        root=Path(v['root'])
        e=f'episode_{i:06d}'
        info=read(root/'annotations'/f'{e}.json')
        seed=info['seed']
        rel=source if i<before else path
        raw=rel/f'seed-{seed}'/info['source']
        tr=read(raw/'success.json')
        assert tr['native_success'] and tr['seed']==seed and tr['max_state_error']<1e-5
        assert info['prefix']==tr['prefix'] and v['spans']==info['spans'] and v['offset']==starts
        a,b=v['spans'][0]
        n=tr['stop']
        assert a==tr['prefix']<b<=n
        if stage=='placement75':assert b==n
        else:assert b<=tr['recover_stop'] and all(s['bits']==3 for s in tr['stages'] if s['stage'] in ('regrasp','lift'))
        table=pq.read_table(root/f'data/chunk-000/{e}.parquet')
        assert len(table)==n
        starts+=n
        st,act=[np.stack(table[x].to_pylist())for x in ['observation.state','action']]
        digest=hashlib.sha256(act.tobytes()).hexdigest()
        assert all(rec['signature']!=digest for rec in samples)
        assert np.isfinite(st).all() and np.isfinite(act).all()
        assert np.array_equal(act[a:n-1],st[a+1:])
        frames=[a,(a+b-1)//2,b-1,n-1]
        strip=Image.new('RGB',(4*240,28+180*2),'white')
        draw_text=ImageDraw.Draw(strip)
        for j,t in enumerate(frames):
            draw_text.text((240*j+4,6),f"{seed}  {t}  {tr['object']}",fill='black')
        for t in range(n):
            with np.load(raw/'native_steps'/('teacher' if t>=a else 'prefix_replay')/f'step-{t:06d}.npz')as f:
                for key,array in [('qpos_target14',st),('action14',act)]:
                    assert np.array_equal(f[key].astype(np.float32),array[t])
                for cam,col in cams.items():
                    rgb=np.asarray(Image.open(io.BytesIO(table[col][t].as_py()['bytes'])))
                    assert np.array_equal(rgb,f[cam]),(seed,t,cam)
                    if i>=before and cam!='right_wrist' and t in frames:
                        for j,idx in enumerate(frames):
                            if t==idx:strip.paste(Image.fromarray(rgb).resize((240,180)),(j*240,28+180*(cam!='head')))
        samples.append(dict(seed=seed,signature=digest,prior=i<before,start=a,end=b,length=n,positive=b-a,object=tr['object'],
                        anchor_mae=tr.get('input_max_mae'),prefix_error=tr['max_state_error'],episode=i))
        if i>=before:shots.append(strip)
        print(i,seed,a,b,n,flush=True)
    assert [v['seed']for v in samples[before:]]==target['passed']
    evidence=dict(phase=stage,collection=target,episodes=samples,totals={k:sum(b-a for r in values for a,b in r['spans'])for k,values in pool.items()},
                  recovery_frames=starts,identical_rgb=starts*3,sample_ratios=draw)
    dest=base/'qa76'
    dest.mkdir(exist_ok=True)
    if shots:
        grid=Image.new('RGB',(960,388*len(shots)),'white')
        for i,strip in enumerate(shots):grid.paste(strip,(0,i*388))
        grid.save(dest/(stage+'.jpg'),quality=90)
    (dest/(stage+'.json')).write_text(json.dumps(evidence,indent=2))
if __name__=='__main__':audit(sys.argv[1])
