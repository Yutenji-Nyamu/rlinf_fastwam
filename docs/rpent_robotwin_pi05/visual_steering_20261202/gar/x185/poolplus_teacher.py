"""Generate only the additional physical suffix. No original shard is rewritten."""
from poolplus186 import *
import argparse
from types import SimpleNamespace


def prepare(name,action,batch):
    home,labels=dirs(name)
    sys.path[:0]=[str(M/'pi185'),str(M/'x185'),str(M/'five182'),str(M)]
    import xdata
    xdata.H=home  # original Frames uses H/x185, identity path is the new manifest
    import encode185 as enc,teacher,torch
    teacher.H=home
    count=read(home/'x186/prepared.json')['starts']
    start=N
    spans=[dict(start=0,stop=N,meta=read(OLD/'.ranges'))]
    ancestors=[OLD]
    if name=='full':
        seed,seedlabels=dirs('seed')
        assert read(DATA/'pool.json')['items'][:len(read(DATA/'seed.json')['items'])]==read(DATA/'seed.json')['items']
        if (seed/'pi185/labels185.json').is_file():
            assert read(seed/'x186/prepared.json')['extra_sha256']==sha(DATA/'seed.json')
            start=read(seed/'pi185/labels185.json')['keys']
            spans.append(dict(start=N,stop=start,meta=read(seedlabels/'delta/.ranges')))
            ancestors.append(seedlabels/'delta')
    out=labels/'delta'
    args=SimpleNamespace(pool='all',start=start,stop=count,calibration='available',batch=batch,
                         shard=1024,compute='fp16',measured=None,out=out)
    if count>start:
        spans.append(dict(start=start,stop=count,meta=enc.identity(args,home,teacher.DIGEST)))
        ancestors.append(out)
    assert spans[0]['meta']['teacher']==teacher.DIGEST
    common=lambda x:{k:v for k,v in x.items() if k!='source'}
    assert all(common(s['meta'])==common(spans[0]['meta']) for s in spans)
    print('sources',[(s['start'],s['stop'],s['meta']['source'])for s in spans],flush=True)
    if action=='dry':
        total=0
        for row in enc.batches(args.pool,args.calibration,batch,start=start,stop=count):
            assert row['calibration']=='execution' and row['K'] is not None and row['E'] is not None
            assert np.array_equal(row['keys'],np.arange(start+total,start+total+len(row['rgb'])))
            total+=len(row['rgb'])
        assert start+total==count
        print('CPU RGB and cameras',total)
        return
    if action=='encode' and count>start:
        import subprocess
        gpu=os.environ['CUDA_VISIBLE_DEVICES']
        assert gpu in ('5','6') and torch.cuda.device_count()==1
        free=int(subprocess.check_output(['nvidia-smi','--id='+gpu,'--query-gpu=memory.free','--format=csv,noheader,nounits']))
        assert free>=14*1024
        torch.cuda.set_per_process_memory_fraction(9.5*2**30/torch.cuda.get_device_properties(0).total_memory,0)
        begin=time.monotonic()
        enc.main(args)
        run=dict(start=start,stop=count,batch=batch,seconds=time.monotonic()-begin,peak_GiB=torch.cuda.max_memory_reserved()/2**30)
        save(home/'pi185/encode_plus.json',run)
        print(run,flush=True)
    from physical185 import build
    bridge=build(home)
    cursor=size=files=0
    from safetensors import safe_open
    for src,span in zip(ancestors,spans):
        assert cursor==span['start'] and read(src/'.ranges')==span['meta']
        for f in sorted(src.glob('keys-*-*.safetensors')):
            assert f.resolve().stat().st_dev==Path.home().stat().st_dev
            a,b=bridge.verify_shard(f)
            assert cursor==a and b<=span['stop']
            with safe_open(str(f),framework='pt',device='cpu') as z:
                assert z.metadata()==span['meta'] and z.get_slice('feature').get_dtype()=='F16'
                if a>=N:
                    assert (z.get_tensor('calibration')==3).all() and torch.isfinite(z.get_tensor('feature')).all()
            link(labels/f.name,f)
            cursor=b
            size+=f.stat().st_size
            files+=1
        assert cursor==span['stop']
    assert cursor==count and files==len(list(labels.glob('keys-*-*.safetensors')))
    save(home/'pi185/label_sources.json',spans)
    res=dict(keys=count,files=files,bytes=size,dtype='fp16',added=count-N,done=time.time())
    print(res)
    save(home/'pi185/labels185.json',res)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name',choices=['seed','full'])
    p.add_argument('action',choices=['encode','verify','dry'])
    p.add_argument('--batch',type=int,default=8)
    a=p.parse_args()
    prepare(a.name,a.action,a.batch)
