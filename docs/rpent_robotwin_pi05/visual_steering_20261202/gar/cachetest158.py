"""Check every row in the CPU prefix copy for 16 and 32 samples per GPU."""
from switch155 import G,M,B,read,write
from pathlib import Path
import tempfile,sys,os,subprocess
def test(w):
    import torch
    torch.set_num_threads(1)
    p=G/f'probe158-{w}-12'
    sys.path.insert(0,str(p))
    from gar_shared130 import SharedPrefix,SHAPE
    from gar_checkpoint125 import FORMAT,WEIGHTS
    import train142 as tr
    j,cfg=tr.prepare('probe')
    payload=torch.load(Path(cfg.actor.gar_parent)/WEIGHTS,map_location='cpu',mmap=True,weights_only=True)
    assert payload.get("gar_format")==FORMAT and len(payload["frozen_sha256"])==64
    b=w//2
    with tempfile.TemporaryDirectory(prefix='copy158-',dir=M/'dense158')as d:
        keys=[(i,b'test')for i in range(b)]
        arr=torch.empty((b,*SHAPE),dtype=torch.bfloat16)
        bank=SharedPrefix(Path(d)/'kv',dict(frames=b,probe=True))
        assert len(bank.prepare(keys,arr)[1])==b
        bank.update((k,torch.full(SHAPE,i+1,dtype=arr.dtype))for i,k in enumerate(keys))
        assert bank.prepare(keys[::-1],arr)==(True,{})
        assert all((a==b-i).all().item() for i,a in enumerate(arr))
        assert bank.report()['conflicts']==0 and not bank.report()['error']
        out=dict(batch=w,rows=b,reverse=True,values=arr.numel(),full_row_bf16_bytes=arr[0].numel()*2,conflicts=0)
        print(out,flush=True)
        write(p/'copy158.json',out)
if __name__=='__main__':
    if sys.argv[1]=='test':test(int(sys.argv[2]))
    else:
        from run152 import PY,env
        results=[]
        for w in [32,64]:
            p=G/f'probe158-{w}-12'
            subprocess.run([PY,'-Bu',__file__,'test',str(w)],cwd=B,env=dict(env(p),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1'),check=True)
            results.append(read(p/'copy158.json'))
        write(M/'cachetest158.json',results)
