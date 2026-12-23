from ready160 import *
def verify():
    import concurrent.futures
    src=(M/'load160.py').read_text()
    assert src.count('        for rank in (0,1):')==1
    src=src.replace('        for rank in (0,1):','        cfg.data.num_workers=0\n        for rank in (0,1):')
    write(M/'real160.py',src)
    spec=read(H/'same.json')
    def one(pair):
        w,l=pair
        p=directory(w,l)
        if not (p/'style_data152.py').is_file():build(w,l)
        subprocess.run([PY,'-Bu',M/'real160.py','images',str(w),str(l)],cwd=B,env=dict(env(p),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1'),check=True,timeout=180)
        out=read(p/'images.json')
        assert out['inputs']==spec['inputs'] and out['hist']==spec['hist'] and out['images']
    with concurrent.futures.ThreadPoolExecutor(3)as pool:list(pool.map(one,[(32,12),(64,12),(64,6)]))
    write(H/'same-ready.json',spec)
    print('same 128',spec['unique'],spec['hist'],flush=True)
    import run160
    run160.switch()
if __name__=='__main__'and sys.argv[1]=='start':verify()
