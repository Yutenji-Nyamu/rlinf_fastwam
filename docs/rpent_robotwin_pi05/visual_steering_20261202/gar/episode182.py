"""Read the 4 x 50 original RoboTwin clean episodes. Store full observation/action sequences."""
from pathlib import Path
import sys,os,json,zipfile,io,hashlib,time
import numpy as np,h5py
from PIL import Image
A=Path(__file__).resolve().parent
M=A.parent
D=M/'multi181'
def read(p):return json.loads(p.read_bytes())
def write(p,r):
    p.parent.mkdir(parents=True,exist_ok=True)
    dest=p.with_name(p.name+f'.{os.getpid()}.part')
    dest.write_text(json.dumps(r,ensure_ascii=False));dest.replace(p)
def decode(rgb):
    with Image.open(io.BytesIO(rgb.tobytes()))as im:
        # Official archive stores OpenCV's encoded BGR byte interpretation.
        return np.asarray(im.convert('RGB').resize((320,240),Image.Resampling.BILINEAR))[:,:,::-1].copy()
def runs(x):
    hits=np.flatnonzero(abs(np.diff(x))>.002)+1
    spans=[]
    if len(hits):
        for sub in np.split(hits,np.where(np.diff(hits)>1)[0]+1):
            a,b=int(sub[0]),int(sub[-1])
            if abs(x[b]-x[a-1])>.32:spans.append([a,b,int(x[b]>.5)])
    return spans
def pack(zroot,t,index,pixel):
    task=read(D/'order.json')[t]
    train=read(D/'tasks'/task/'training.json')
    src=next(r for r in read(zroot/'source_manifest.json')['sources']if r['name']==task)
    with zipfile.ZipFile(src['native_archive'])as z:
        for i in index:
            row=train[i]
            dest=A/'normal'/str(t)/str(i);dest.mkdir(parents=True,exist_ok=True)
            if pixel and (dest/'aligned.json').exists():continue
            name=src['native_file_template'].format(episode_index=i)
            with h5py.File(io.BytesIO(z.read(name)),'r')as f:
                q=f['joint_action/vector'][:]
                n=len(q)-1
                assert n>=1 and q.shape==(n+1,14) and np.isfinite(q).all()
                if not pixel:
                    ann=read(zroot/'annotations'/task/f'episode_{i:06}.json')
                    assert ann['episode_index']==i and ann['task']==task
                    labels=[[s['subtask_id'],int(s['start_frame']),int(s['end_frame']),s['arms']] for s in ann['segments']]
                    meta=dict(**row,n=n,t=t,task=task,runs=[runs(q[:,j])for j in (6,13)],segments=labels,source_crc=z.getinfo(name).CRC)
                    np.save(dest/'q.npy',q)
                    write(dest/'meta.json',meta)
                else:
                    assert np.array_equal(q,np.load(dest/'q.npy'))
                    rgb=np.lib.format.open_memmap(dest/'rgb.part',mode='w+',dtype='u1',shape=(n+1,3,240,320,3))
                    camera={}
                    import pyarrow.parquet as pq
                    table=pq.read_table(Path(src['canonical_root'])/'data/chunk-000'/f'episode_{i:06}.parquet')
                    assert len(table)==n
                    assert np.allclose(q[:-1],np.array(table['observation.state'].to_pylist()),rtol=0,atol=1e-6)
                    assert np.allclose(q[1:],np.array(table['action'].to_pylist()),rtol=0,atol=1e-6)
                    differences=[]
                    for j,k in enumerate(['head_camera','left_camera','right_camera']):
                        x=f['observation'][k];color=x['rgb'][:]
                        field='observation.images.'+['cam_high','cam_left_wrist','cam_right_wrist'][j]
                        for h in range(n):
                            with Image.open(io.BytesIO(table[field][h].as_py()['bytes']))as im:
                                rgb[h,j]=np.asarray(im.convert('RGB').resize((320,240),Image.Resampling.BILINEAR))
                        rgb[n,j]=decode(color[n])
                        for h in (0,n//2,n-1):
                            sample=decode(color[h]).astype(float)
                            differences.append([float(np.abs(x-rgb[h,j]).mean())for x in (sample,sample[:,:,::-1])])
                        for key in ['intrinsic_cv','extrinsic_cv']:
                            camera[k+'_'+key]=x[key][:]
                    assert np.ptp(rgb,axis=(2,3,4)).min()>0
                    rgb.flush();del rgb
                    os.replace(dest/'rgb.part',dest/'rgb.npy')
                    np.savez_compressed(dest/'cameras.npz',**camera)
                    write(dest/'aligned.json',dict(frames=n+1,starts=n,views=3,shape=[240,320],source_crc=z.getinfo(name).CRC,
                        colors='RGB canonical training PNG, native final state',mae=differences))
            print('ready',task,i,n,pixel,flush=True)
if __name__=='__main__':
    from concurrent.futures import ThreadPoolExecutor
    root=Path(sys.argv[1])
    with ThreadPoolExecutor(4)as pool:
        for pix in [False,True]:
            jobs=[pool.submit(pack,root,t,range(50),pix)for t in range(1,5)]
            for job in jobs:job.result()
