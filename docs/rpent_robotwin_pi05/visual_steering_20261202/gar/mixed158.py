"""Use the actual local width for every mixed cache copy. Validate on CPU, never alter active trainers."""
import sys,os,subprocess,tempfile
from pathlib import Path
from switch155 import M,G,B,read,write
from concurrent.futures import ThreadPoolExecutor
def fix(src):
    assert src.count('else:copy(range(16))')==1
    assert src.count('list(self.executor.map(copy,[range(8),range(8,16)]))')==1
    return src.replace('        views=stage.view(torch.uint16).numpy()',"""        if len(keys)!=stage.shape[0]:raise ValueError("mismatched cache batch")
        views=stage.view(torch.uint16).numpy()""").replace(
        'list(self.executor.map(copy,[range(8),range(8,16)]))',
        'n=len(keys)\n            list(self.executor.map(copy,[range(n//2),range(n//2,n)]))'
    ).replace('else:copy(range(16))','else:copy(range(len(keys)))')
def check(w):
    p=G/f'probe158-{w}-12'
    sys.path.insert(0,str(p))
    import train142,gar_shared130 as sh
    import torch,types
    torch.set_num_threads(1)
    old=(p/'style_cache152.py').read_text()
    b=w//2
    results=[]
    with tempfile.TemporaryDirectory(prefix='mixed158-',dir=M/'dense158') as d:
        banks=[sh.SharedPrefix(Path(d)/'kv',dict(frames=(b+4)//5,index=i))for i in range(5)]
        keys=[([0,13460,18823,20080,33540][i%5]+i//5,b'text')for i in range(b)]
        for i,k in enumerate(keys):banks[i%5].update([((i//5,k[1]),torch.full(sh.SHAPE,i+1,dtype=torch.bfloat16))])
        stage=torch.empty((b,*sh.SHAPE),dtype=torch.bfloat16)
        for name,source in [('previous',old),('dynamic',fix(old))]:
            code=types.ModuleType('trial')
            exec(compile(source,'style_cache152.py','exec'),code.__dict__)
            for parts in [1,2]:
                node=code.Prefix(*banks)
                stage.fill_(-1)
                with ThreadPoolExecutor(2)as pool:
                    if parts==2:node.executor=pool
                    assert node.prepare(keys[::-1],stage)==(True,{})
                passed=sum((a==b-i).all().item()for i,a in enumerate(stage))
                results.append(dict(version=name,workers=parts,rows=b,exact=passed))
                assert passed==(b if name=='dynamic'else 16)
        assert all(x.report()['conflicts']==0 and not x.report()['error']for x in banks)
    print(results,flush=True)
    write(p/'mixed158.json',results)
if __name__=='__main__':
    if sys.argv[1]=='test':check(int(sys.argv[2]))
    else:
        from run152 import PY,env
        results=[]
        for w in [32,64]:
            p=G/f'probe158-{w}-12'
            subprocess.run([PY,'-Bu',__file__,'test',str(w)],cwd=B,env=dict(env(p),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1'),check=True)
            results.extend(read(p/'mixed158.json'))
        write(M/'mixed158.json',results)
