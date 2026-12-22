"""Revalidate the unchanged 1,245-row prefix of the extended recovery bank.
No checkpoint, model, Ray, optimizer, training recipe or sampling edits.
check computes the proof. start only populates uncommitted, proof-matched slots."""
import os,sys,json,hashlib,fcntl,time,re
from pathlib import Path
H=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError('Validation requires Python assertions enabled')
G=H.parent
B=G.parents[2]
A=G/'train149a'
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
job=Path(read(G/'finished.json')['raw']).parents[2]/'gar149a-one'
if os.environ.get('CPU_INHERIT150')!='1':
    exe=Path.home()/'venvs/rlinf-7d07-openpi-robotwin/bin/python'
    env=dict(os.environ,CPU_INHERIT150='1',CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',
             PYTHONPATH=os.pathsep.join(map(str,[A,B/'training',B/'rlinf',B/'ops',B/'rlinf/docs/rpent_robotwin_pi05/visual_steering_20261202/gar'])),
             HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',USE_TF='0')
    os.execve(exe,[str(exe),'-Bu',str(H/'inherit150.py'),sys.argv[1]],env)
import torch,numpy as np
from omegaconf import OmegaConf
from gar_shared130 import digest,SHAPE,ROW_BYTES,RECORD
from gar_cache124 import row_keys
from retry_data148 import metadata
from openpi.models.model import Observation
from openpi.training import data_loader as dl
from rlinf.data.storage.lerobot import resolve_lerobot_repo_id
from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config
from speed150 import progress
assert __debug__ and sys.argv[1] in ('check','start') and not torch.cuda.is_available()
apply=sys.argv[1]=='start'
torch.set_num_threads(1)
root=Path('/dev/shm')/f'gar-kv130-{os.getuid()}'
vision=root.parent/f'size-siglip-{os.getuid()}'
def inside(folder,file):
    f=folder/file
    assert f.is_file() and f.resolve()==f and f.stat().st_uid==os.getuid() and f.stat().st_nlink==1
    return f
def bank(run,count):
    tag=read(run/'prefix125-rank-0.json')['added']['prefix_key']
    d=root/tag
    a=inside(d,'identity.json')
    assert sha(a)==tag and d.parent==root
    s=read(a);v=vision/s['vision']
    b=inside(v,'identity.json')
    assert sha(b)==v.name and v.parent==vision
    assert read(b)['frames']==s['frames']==count
    assert read(b)['addition143']==s['addition143']
    for folder,name,size in [(v,'ready.u8',3),(v,'features.bf16',3*1048576),(d,'ready',RECORD),(d,'prefix.bf16',ROW_BYTES)]:
        assert inside(folder,name).stat().st_size==count*size
    return d,v,s,read(b)
N=1245
old,v1,s1,x1=bank(job.parent/'gar143-one',N)
new,v2,s2,x2=bank(job,N+12)
assert dict(s1,frames=N+12,vision=s2['vision'],addition143=s1['addition143']+'-retry-'+sha(H/'bank148.json'))==s2
assert dict(x1,frames=N+12,addition143=s2['addition143'])==x2
assert all(sha(G/'train143'/k)==sha(A/k) for k in ['train142_data.py','mix141.py','mix143.json'])
assert (v1/'ready.u8').read_bytes()==b'\1'*(N*3)
r=(old/'ready').read_bytes()
assert r[::RECORD]==b'\1'*N
cfg=OmegaConf.load(max(job.glob('launches/*/size_ranking.yaml')))
assert Path(cfg.actor.mix142)==A/'mix143.json' and cfg.actor.addition143==s2['addition143']
assert not cfg.actor.model.openpi.sft_image_augmentation
ds=metadata(cfg)
assert len(ds.focus)==16
# Exact cold/warm forecast and matched driver timings, including the preceding 12-step probe.
def timings():
    z={}
    for f in sorted(job.glob('launches/*/driver.log')):
        for m in progress.finditer(f.read_bytes()):z[int(m[1])]=float(m[5])
    return z
def forecast():
    ticks=timings()
    seen=set(range(18823));cold=[];warm=[];steps=[]
    for i in range(1,8001):
        before=len(seen)
        for j in range((i-1)*32,i*32):seen.add(ds.index(j))
        if len(seen)>before:steps.append(i)
        if i>12 and i in ticks and i%500:(cold if len(seen)>before else warm).append(ticks[i])
        if i==12:assert len(seen)==18848,len(seen)
        if len(seen)==20080:break
    assert len(seen)==20080
    def fmt(t):return dict(n=len(t),p50=round(float(np.median(t)),5) if t else None,seconds=round(sum(t),4))
    return dict(before=max(ticks),no_import_last_miss=i,missing_batches_after_probe=sum(j>12 for j in steps),
                cold=fmt(cold),warm=fmt(warm),pending=sum(j>max(ticks)for j in steps))
out=forecast()
print('paired',out,flush=True)
# Recompute the actual transformed prompt, state and per-camera masks for every original row.
rows=read(A/'mix143.json')['all'][-19:]
src,={x['root'] for x in rows}
model=cfg.actor.model
c=get_openpi_config(model.openpi.config_name,model_path=model.model_path,repo_id=resolve_lerobot_repo_id(src),data_kwargs=model.openpi_data)
dc=c.data.create(c.assets_dirs,c.model)
dataset=dl.transform_dataset(dl.create_torch_dataset(dc,c.model.action_horizon,c.model),dc)
assert len(dataset)==N
valid=[]
for i in range(N):
    _,row,t,_=ds.at(i+18823)
    assert row['root']==src and row['offset']+t==i
    ex=dataset[i]
    def collate(a):
        return {k:collate(v) for k,v in a.items()} if isinstance(a,dict) else np.stack([a])
    obs=Observation.from_dict(collate(ex))
    seq=np.asarray(obs.tokenized_prompt_mask)[0]
    assert seq.shape==(200,) and np.all(seq[:-1]>=seq[1:])
    assert len(obs.image_masks)==3 and all(map(bool,obs.image_masks.values()))
    key,=row_keys((obs,None,None,[i]))
    assert r[i*RECORD+1:i*RECORD+RECORD]==digest(key),(i,seq.sum())
    valid.append(768+int(seq.sum()))
    if i%250==0:print('keys',i,valid[-1],flush=True)
def mmap(d,n):return np.memmap(d/'prefix.bf16',np.uint16,'r',shape=(n,18,2,968,256))
u,v=mmap(old,N),mmap(new,N+12)
vshape=(3,1048576)
img1,img2=[np.memmap(d/'features.bf16','u1','r',shape=(n,*vshape))for d,n in [(v1,N),(v2,N+12)]]
def paired():
    count=pad=images=0
    now=(new/'ready').read_bytes()
    vis=(v2/'ready.u8').read_bytes()
    for i,k in enumerate(valid):
        if vis[i*3:i*3+3]==b'\1'*3:
            assert np.array_equal(img1[i],img2[i])
            images+=1
        if now[i*RECORD]:
            assert now[i*RECORD:i*RECORD+RECORD]==r[i*RECORD:i*RECORD+RECORD]
            assert np.array_equal(u[i,:,:,:k],v[i,:,:,:k]),('unmasked difference',i)
            count+=1
            pad+=int(not np.array_equal(u[i,:,:,k:],v[i,:,:,k:]))
    assert count>=50
    return dict(confirmed=count,pad_only=pad,images=images)
out.update(verified_keys=N,valid_positions=[min(valid),max(valid)],overlap=paired())
print('MATCH',out,flush=True)
if not apply:
    (H/'checked150.json').write_text(json.dumps(out,indent=2)+'\n')
else:
    # Use the original single-slot publication protocol. Image views precede K/V.
    proof=read(H/'checked150.json')
    assert proof['verified_keys']==N and out['overlap']['confirmed']>=proof['overlap']['confirmed']
    assert (os.statvfs(root).f_bavail*os.statvfs(root).f_frsize) > N*(ROW_BYTES+3145728)
    assert read(B/'size-ranking-1207/queue.json')['stage']=='gar149_train_a'
    assert not (H/'applied150.json').exists()
    start=time.time()
    published=[]
    for folder,src,name,ready,mutex,n,count in [
        (v2,v1,'features.bf16','ready.u8','writer.lock',1048576,3*N),
        (new,old,'prefix.bf16','ready','ready',ROW_BYTES,N)]:
        stride=1 if name=='features.bf16' else RECORD
        with inside(folder,mutex).open('r+b',buffering=0) as lock, inside(folder,ready).open('r+b',buffering=0) as marks, \
             inside(src,name).open('rb',buffering=0) as orig, inside(folder,name).open('r+b',buffering=0) as dst:
            wrote=0
            for i in range(count):
                pos=i*stride
                if os.pread(marks.fileno(),1,pos)==b'\x01':continue
                row=os.pread(orig.fileno(),n,i*n)
                assert len(row)==n
                fcntl.flock(lock,fcntl.LOCK_EX)
                try:
                    status=os.pread(marks.fileno(),1,pos)
                    if status==b'\x01':continue
                    assert status==b'\0'
                    if os.pwrite(dst.fileno(),row,i*n)!=n:raise OSError('Incomplete data write')
                    assert os.pread(dst.fileno(),n,i*n)==row
                    if stride>1:
                        if os.pwrite(marks.fileno(),r[pos+1:pos+stride],pos+1)!=stride-1:raise OSError('Incomplete digest')
                    if os.pwrite(marks.fileno(),b'\x01',pos)!=1:raise OSError('Missing ready flag')
                    wrote+=1
                finally:
                    fcntl.flock(lock,fcntl.LOCK_UN)
            published.append(wrote)
    out.update(before_publish=out['before'],step_after_publish=max(timings()),published_views=published[0],
               published_kv=published[1],copy_seconds=round(time.time()-start,3),verified_after=paired())
    assert out['verified_after']['confirmed']==out['verified_after']['images']==N
    (H/'applied150.json').write_text(json.dumps(out,indent=2)+'\n')
    print('COPIED',out,flush=True)
