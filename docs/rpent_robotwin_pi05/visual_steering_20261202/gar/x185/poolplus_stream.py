"""Asynchronous episode-local labeling during capture. No speculative sample is admitted.

On CPU, finish a full manifest and remap verified cache records by stable key
into exact global [start,stop) shards. Prefer the original physical suffix IDs.
"""
from poolplus186 import *
from poolplus_variant import folder,KEY
import argparse,fcntl,subprocess
from safetensors import safe_open
from safetensors.torch import save_file
from types import SimpleNamespace
import torch

sys.path[:0]=[str(M/'pi185'),str(M/'x185'),str(M/'five182'),str(M)]
import xdata,source185 as source,encode185 as enc,teacher

LOCAL=STORE/'poolplus186'/'by_key'
SEED=read(DATA/'seed.json')['items']
SKIP={r['key'] for r in SEED}
BATCH=8


def inputs(r):
    d=folder(r)
    assert d==Path(r['folder'])
    assert d.resolve().stat().st_dev in (Path.home().stat().st_dev,BASE.stat().st_dev)
    assert r['source']=='replayed' and r['success'] and r['stable'] and r['style']=='recovery'
    assert r['n']==r['frames'] and r['starts']==list(range(r['cut'],r['n']))
    frames=np.array(r['starts'])
    k,e,tag=source.cameras('replayed',d,frames)
    digest=hashlib.sha256(k.tobytes()+e.tobytes()+(d/'offsets.npy').read_bytes()).hexdigest()
    meta=dict(key=r['key'],rgb=r['sha256'],camera=digest,teacher=teacher.DIGEST,compute='fp16',
              views='head,left,right',calibration=tag,grid='4x4 row-major',cut=str(r['cut']),stop=str(r['n']))
    return d,frames,k,e,meta


def one(model,r,mode):
    d,frames,k,e,meta=inputs(r)
    f=LOCAL/(r['key']+'.safetensors')
    if f.is_file():
        with safe_open(str(f),framework='pt',device='cpu') as z:
            assert meta==z.metadata()
        return
    assert sha(d/'rgb.zst')==r['sha256']
    reader=xdata.Frames()
    reader.lookup=np.stack([np.zeros_like(frames),frames,np.zeros_like(frames),np.arange(len(frames))],1)
    reader.sources=[['replayed',str(d)]]
    t=time.monotonic()
    feats=[]
    try:
        for i in range(0,len(frames),BATCH):
            rgb=np.stack([reader[j][0] for j in range(i,min(i+BATCH,len(frames)))])
            assert rgb.dtype==np.uint8 and rgb.shape[1:]==(3,224,224,3)
            if mode=='dry':continue
            data=dict(rgb=rgb,K=k[i:i+BATCH],E=e[i:i+BATCH])
            feat=enc.infer(model,data,'fp16')
            assert torch.isfinite(feat).all()
            feats.append(feat)
    finally:
        if hasattr(reader,'photos'):reader.photos.close()
    if mode=='dry':return
    tmp=f.with_suffix('.part.'+str(os.getpid()))
    save_file(dict(feature=torch.cat(feats),frame=torch.from_numpy(frames)),str(tmp),metadata=meta)
    tmp.replace(f)
    print(json.dumps(dict(key=r['key'],frames=len(frames),seconds=round(time.monotonic()-t,3),
          peak_GiB=torch.cuda.max_memory_reserved()/2**30)),flush=True)


def worker():
    gpu=os.environ['CUDA_VISIBLE_DEVICES']
    assert gpu in ('5','6')
    print('wait for the first completed additional episode',gpu,time.time(),flush=True)
    while not (DATA/'pool.json').is_file() and len(read(DATA/'partial.json')['items'])<=len(SEED):
        time.sleep(3.)
    assert gpu in ('5','6') and torch.cuda.device_count()==1
    free=int(subprocess.check_output(['nvidia-smi','--id='+gpu,'--query-gpu=memory.free','--format=csv,noheader,nounits']))
    assert free>=8*1024
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(5.8*2**30/torch.cuda.get_device_properties(0).total_memory,0)
    LOCAL.mkdir(exist_ok=True)
    with torch.inference_mode(), (LOCAL/f'worker-{gpu}.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        model=teacher.teacher().cuda()
        print('ready',gpu,time.time(),flush=True)
        while True:
            complete=(DATA/'pool.json').is_file()
            doc=read(DATA/('pool.json' if complete else 'partial.json'))
            items=[r for r in doc['items'] if r['key'] not in SKIP and not (LOCAL/(r['key']+'.safetensors')).exists()]
            if not items and complete:
                print('finished',gpu,time.time(),flush=True)
                return
            busy=False
            for r in items:
                key=r['key']
                assert key==f"xrecover186-{r['t']}-{r['seed']}"
                with (LOCAL/(key+'.lock')).open('a+b') as f:
                    try: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError: continue
                    one(model,r,'encode')
                    busy=True
            if not busy:time.sleep(2.)


def pack():
    from poolplus_teacher import prepare
    home,labels=dirs('full')
    seed,first=dirs('seed')
    extra=read(home/'effective.json')['items']
    assert extra[:len(SEED)]==SEED
    meta=read(home/'x186/prepared.json')
    assert meta['extra_sha256']==sha(DATA/'pool.json')
    assert meta['effective_sha256']==sha(home/'effective.json')
    while not (BASE/'poolplus_smooth_teacher.json').is_file():
        time.sleep(2.)
    a=read(seed/'pi185/labels185.json')['keys']
    args=SimpleNamespace(pool='all',start=a,stop=meta['starts'],calibration='available',compute='fp16',measured=None)
    identity=enc.identity(args,home,teacher.DIGEST)
    out=labels/'delta'
    out.mkdir(parents=True,exist_ok=True)
    if (out/'.ranges').exists():assert read(out/'.ranges')==identity
    save(out/'.ranges',identity)
    ledger=[]
    for j,r in enumerate(extra[len(SEED):],len(SEED)):
        d,frames,k,e,expected=inputs(r)
        f=LOCAL/(r['key']+'.safetensors')
        if r['key']==KEY:
            assert sha(f)==read(BASE/'poolplus_smooth_teacher.json')['sha256']
        b=a+len(frames)
        dest=out/f'keys-{a:09d}-{b:09d}.safetensors'
        with safe_open(str(f),framework='pt',device='cpu') as z:
            assert z.metadata()==expected and np.array_equal(z.get_tensor('frame').numpy(),frames)
            feats=z.get_tensor('feature')
            assert feats.dtype==torch.float16 and tuple(feats.shape)==(len(frames),*enc.SHAPE)
            assert torch.isfinite(feats).all()
            const=lambda v:torch.full((len(frames),),v,dtype=torch.int32)
            data=dict(key=torch.arange(a,b),feature=feats,frame=z.get_tensor('frame').int(),
                      episode=const(E+j),task=const(r['t']),calibration=const(enc.CAL.index('execution')))
            if not dest.exists():
                tmp=dest.with_suffix('.part')
                save_file(data,str(tmp),metadata=identity)
                tmp.replace(dest)
            else:
                with safe_open(str(dest),framework='pt',device='cpu') as check:
                    assert all(torch.equal(value,check.get_tensor(key)) for key,value in data.items())
        ledger.append(dict(key=r['key'],first=a,stop=b,sha256=sha(dest)))
        a=b
    assert a==meta['starts']
    save(home/'pi185/delta_checksums.json',ledger)
    prepare('full','verify',BATCH)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['dry','worker','pack'])
    mode=p.parse_args().mode
    if mode=='worker':worker()
    elif mode=='pack':pack()
    else:
        sample=read(DATA/'partial.json')['items']
        for r in sample[:4]:one(None,r,'dry')
        print('dry read ok',len(sample[:4]))
