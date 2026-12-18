"""Compact local index for official demos. No images or motion values are copied into the index."""
import sys,json,hashlib,io
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from guide_data111 import windows,mask_grid
from nested import CHANNELS,ranks

VIEWS=['observation.images.cam_'+s for s in ('high','left_wrist','right_wrist')]

def build(state,action):
    """Rank from the expert for training only. No preference for future feedback events."""
    state=state.astype(np.float64)
    action=action.astype(np.float64)
    s,a,valid=windows(state,action)
    lengths=valid.sum(1)
    order=np.zeros((len(s),4,50),np.uint8)
    for length in np.unique(lengths):
        rows=np.flatnonzero(lengths==length)
        seq=np.concatenate((s[rows,None],a[rows,:length]),axis=1)
        for c,sl in enumerate(CHANNELS):
            order[rows,c,:length]=ranks(seq[:,:,sl],int(length))
    return order

def mask(order,budgets):
    """One-based local action numbers. Zero is padding, never an actual target."""
    if np.shape(budgets)!=order.shape[:2] or np.any((budgets<0)|(budgets>50)):
        raise ValueError('Expected one 0..50 count per arm and jaw per row')
    t=np.arange(50)
    out=np.zeros((len(order),50,14),dtype=bool)
    for c,sl in enumerate(CHANNELS):
        row,rank=np.nonzero((t<budgets[:,c,None])&(order[:,c]>0))
        out[row,order[row,c,rank].astype(int)-1,sl]=True
    return out

def make(z,target):
    raw=json.loads((z/'regrasp-v1/clean-pools.json').read_bytes())['raw']
    assert len(raw)==50
    target.mkdir(exist_ok=False)
    rows=[]
    rng=np.random.default_rng(112)
    for i,row in enumerate(raw):
        root=Path(row['root'])
        path=root/f'data/chunk-000/episode_{i:06d}.parquet'
        cols=pq.read_table(path,columns=['observation.state','action','frame_index','episode_index','task_index',*VIEWS],use_threads=False)
        s,a=(np.stack(cols[k].to_pylist())for k in ('observation.state','action'))
        assert s.shape==a.shape==(len(cols),14) and np.array_equal(s[1:],a[:-1])
        assert np.array_equal(cols['frame_index'].to_numpy(),np.arange(len(a)))
        assert (cols['episode_index'].to_numpy()==i).all()
        images=[]
        for name in VIEWS:
            v=cols[name]
            assert v.null_count==0
            for j in (0,len(a)//2,len(a)-1):
                r=v[j].as_py()
                with Image.open(io.BytesIO(r['bytes']) if r['bytes'] else root/r['path']) as im:
                    im.load()
                    images.append([*im.size,im.mode])
        file=target/f'ep_{i:02d}.npy'
        np.save(file,build(s,a),allow_pickle=False)
        rr=np.load(file,allow_pickle=False)
        now,act,valid=windows(s.astype(float),a.astype(float))
        budgets=rng.integers(0,51,size=(len(a),4))
        budgets[0]=0
        budgets[-1]=50
        known=mask(rr,budgets)
        assert np.array_equal(known,mask_grid(now,act,valid,budgets))
        full=mask(rr,np.full_like(budgets,50))
        assert (full==valid[...,None]).all()
        rows.append(dict(episode=i,starts=len(a),pictures=len(images),tasks=np.unique(cols['task_index'].to_numpy()).tolist(),
            sizes=images[::3],command_sha256=hashlib.sha256(a.tobytes()).hexdigest(),
            order_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),nbytes=file.stat().st_size))
    obj=dict(episodes=rows,starts=sum(r['starts']for r in rows),decoded=sum(r['pictures']for r in rows),
             bytes=sum(r['nbytes'] for r in rows),sources='official 50',horizon=50)
    (target/'index.json').write_text(json.dumps(obj))
    return obj

if __name__=='__main__':print('INDEX='+json.dumps(make(*map(Path,sys.argv[1:3]))))
