"""Attach teacher shards without changing old records, verify all physical keys incl time offsets."""
from cohort187 import *
from teacher187 import stream,LABELS
from merge187 import N,E,L,PARENT,sha,link
import torch,numpy as np,time
from safetensors import safe_open
from safetensors.torch import save_file
from types import SimpleNamespace
from physical185 import build
def run():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    home=H/'pool187/full';labels=LABELS/'full'
    old=Path.home()/'gar183/poolplus186/full'
    a=N
    meta=read(home/'x186/prepared.json')
    assert not meta['rehearsal'] and meta['extra_sha256']==sha(D/'pool.json')
    extra=read(home/'effective.json')['items']
    assert len(extra)==58 and all(r['drift']<1e-5 for r in extra)
    args=SimpleNamespace(pool='all',start=a,stop=meta['starts'],calibration='available',compute='fp16',measured=None)
    identity=stream.enc.identity(args,home,stream.teacher.DIGEST)
    out=labels/'delta'
    out.mkdir(parents=True,exist_ok=True)
    if (out/'.ranges').exists():assert read(out/'.ranges')==identity
    save(out/'.ranges',identity)
    ledger=[]
    for j,r in enumerate(extra):
        d,frames,k,e,expected=stream.inputs(r)
        f=stream.LOCAL/(r['key']+'.safetensors')
        b=a+len(frames)
        dest=out/f'keys-{a:09d}-{b:09d}.safetensors'
        with safe_open(str(f),framework='pt',device='cpu') as z:
            assert z.metadata()==expected and np.array_equal(z.get_tensor('frame').numpy(),frames)
            feats=z.get_tensor('feature')
            assert feats.dtype==torch.float16 and tuple(feats.shape)==(len(frames),*stream.enc.SHAPE)
            assert torch.isfinite(feats).all()
            const=lambda v:torch.full((len(frames),),v,dtype=torch.int32)
            data=dict(key=torch.arange(a,b),feature=feats,frame=z.get_tensor('frame').int(),
                      episode=const(E+j),task=const(r['t']),calibration=const(stream.enc.CAL.index('execution')))
            if not dest.exists():
                tmp=dest.with_suffix('.part')
                save_file(data,str(tmp),metadata=identity)
                tmp.replace(dest)
            with safe_open(str(dest),framework='pt',device='cpu') as check:
                assert all(torch.equal(value,check.get_tensor(key)) for key,value in data.items())
        ledger.append(dict(key=r['key'],first=a,stop=b,sha256=sha(dest)))
        a=b
    assert a==meta['starts']
    save(home/'pi185/delta_checksums.json',ledger)
    spans=read(PARENT/'pi185/label_sources.json')
    assert spans[-1]['stop']==N
    spans.append(dict(start=N,stop=a,meta=identity))
    common=lambda x:{k:v for k,v in x.items() if k!='source'}
    assert all(common(s['meta'])==common(identity)for s in spans)
    bridge=build(home)
    cursor=size=files=0
    for src in [old,out]:
        for f in sorted(src.glob('keys-*-*.safetensors')):
            assert f.resolve().stat().st_dev==Path.home().stat().st_dev
            a,b=bridge.verify_shard(f)
            span=next(s for s in spans if s['start']<=a<s['stop'])
            assert cursor==a and b<=span['stop']
            with safe_open(str(f),framework='pt',device='cpu')as z:
                assert z.metadata()==span['meta'] and z.get_slice('feature').get_dtype()=='F16'
                if a>=N:assert (z.get_tensor('calibration')==3).all()
            link(labels/f.name,f)
            cursor=b;size+=f.stat().st_size;files+=1
    assert cursor==meta['starts'] and files==len(list(labels.glob('keys-*-*.safetensors')))
    save(home/'pi185/label_sources.json',spans)
    lookup=np.load(home/'x186/lookup.npy',mmap_mode='r')
    checked=bridge.keys(np.arange(L,len(lookup)))
    assert np.array_equal(checked[:,0],lookup[L:,3])
    for i,offset in enumerate([0,40,80,120,160]):
        keys=checked[:,i];yes=keys!=-1
        assert np.all(keys[yes]==lookup[L:,3][yes]+offset)
        assert np.array_equal(bridge.episode[keys[yes]],lookup[L:,0][yes])
    res=dict(keys=cursor,files=files,bytes=size,dtype='fp16',added=cursor-N,done=time.time(),
             windows=(checked!=-1).sum(0).tolist(),new_shards=len(ledger))
    save(home/'pi185/labels185.json',res)
    print('teacher checked',res)
if __name__=='__main__':run()
