"""X186. Extend a live B256 run using the immutable original draw prefix and optimizer."""
from pathlib import Path
import json, os, shutil, sys, hashlib, time
import numpy as np
L=Path(__file__).resolve().parent
M=L.parent
S=M/'xplus186'
D=M.parent/'handoff182/poolplus186/full/x186'
RUN=D/'run'
read=lambda p:json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(path,obj):
    tmp=path.with_suffix('.writing')
    tmp.write_text(json.dumps(obj,indent=1))
    tmp.replace(path)

def rep(src,a,b,count=1):
    assert src.count(a)==count,(a,src.count(a))
    return src.replace(a,b)

def build():
    assert L==M/'xlong186' and not (D/'curve50.json').exists()
    meta=read(D/'prepared.json')
    assert meta['variant']=='poolplus186' and meta['windows']==7680000
    assert meta['draws']==sha(D/'draws.npy')==read(D/'ready_poolplus.json')['draws']
    assert meta['episodes']==2923 and meta['starts']==640086
    orig=np.load(D/'draws.npy').ravel()
    assert orig.size==7680000 and np.unique(orig).size==750639
    rng=np.random.default_rng(18650000)
    # Sampling without replacement from the actual weighted multiset. New
    # steps get independent masks, noise and dropout, as in the original code.
    more=rng.permutation(orig)[:5120000]
    out=np.concatenate((orig,more))
    np.save(D/'draws50.npy',out,allow_pickle=False)
    assert np.array_equal(np.load(D/'draws50.npy')[:orig.size],orig)
    assert np.array_equal(np.unique(out),np.unique(orig))
    m=dict(meta,steps=50000,windows=len(out),draws=sha(D/'draws50.npy'),
           parent_30k=meta['draws'],added_draws=int((out>=824493).sum()),shuffle_seed=18650000)
    for k in ['by_task','by_category','added_by_task','mean_valid']:m.pop(k,None)
    put(D/'prepared50.json',m)
    sources=read(D/'sources-run.json')
    sources.update({'eval185.py':read(S/'evalplus.json')['eval185.py']['after'],
                    'memo186.py':'6ebf30eafcfe1a051e6802ec3538e361bff9b4ce32466dcb591cb6cc132f2c1a'})
    checks={}
    for name in ['train185.py','prefix186.py','loader185.py','goals186.py','xmodel.py','xdata.py',
                 'poolplus186.py','poolplus_variant.py','poolplus_reader.py','poolplus_times.py','semguide186.py','guideplan186.py','joint186.py','eval185.py','evalprep.py','evalsolver.py',
                 'inferrpc.py','infer185.py','evalfollow.py','memo186.py','buckets186.py','plusrun186.py','job186.py']:
        f=(M/'x186' if name=='job186.py' else S)/name
        if name in sources:assert sources[name]==sha(f),name
        s=f.read_text()
        if name=='train185.py':
            s=s.replace("D/'draws.npy'","D/'draws50.npy'").replace("prepared.json","prepared50.json")
            s=rep(s,"step<=30000","step<=50000")
            s=rep(s,"test['draws']==meta['draws']","test['draws']==meta['parent_30k']")
            s=rep(s,"ck['draws']==read(D/'prepared50.json')['draws']",
                  """ck['draws']==read(D/'prepared50.json')['parent_30k' if initial==CHANGE else 'draws']""")
            s=rep(s,"[27000] if step>=27000 else []","[k for k in (27000,30000,45000) if step>=k]")
            s=rep(s,"def rates(i):",'''CHANGE = json.loads((RUN.parent/'curve50.json').read_bytes())['at']
def rates(i):''')
            s=rep(s,"math.pi*(i+1-1000)/29000","math.pi*((min(i+1,CHANGE)-1000)+(30000-CHANGE)*max(i+1-CHANGE,0)/(50000-CHANGE))/29000")
            s=rep(s,'np.unique(remaining)','np.unique(remaining if mode=="probe" else samples)')
            s=rep(s,'    fd = shared_fd()\n    os.ftruncate(fd, size)',"""    keeper=read(D/'curve50.json')
    source=Path('/proc')/str(keeper['pid'])/'fd'/str(keeper['fd'])
    if not probe and source.exists() and source.stat().st_ino==keeper['inode']:
        fd=os.open(source,os.O_RDONLY)
        assert os.fstat(fd).st_size==size and os.fstat(fd).st_ino==keeper['inode']
        os.environ['REUSED_FD186']=str(keeper['inode'])
    else:
        fd=shared_fd()
        os.ftruncate(fd,size)""")
            s=rep(s,"    table = reuse_prefix(proc,base,keys,rank,fd,probe,micro,cached)",'''    if not probe and str(os.fstat(fd).st_ino)==os.environ.get('REUSED_FD186'):
        import mmap
        store=mmap.mmap(fd,0,access=mmap.ACCESS_COPY)
        table=torch.frombuffer(store,dtype=torch.bfloat16).view(len(keys),*CACHE_SHAPE)
        assert len(keys)==750639 and torch.isfinite(table[::8192]).all()
        print("50k prefix retained",rank,os.fstat(fd).st_ino,len(keys),flush=True)
    else:
        table=cached(proc,base,keys,rank,fd,probe,micro)''')
        if name=='xdata.py':
            s=rep(s,"30000, 256","50000, 256").replace("D/'draws.npy'","D/'draws50.npy'")
        if name=='job186.py':
            s=s.replace("==30000","==50000").replace("Z/'prepared.json'","Z/'prepared50.json'").replace("==7680000","==12800000")
        if name=='eval185.py':
            s=s.replace('30000','50000')
            s=rep(s,"def run(t,size,lanes):","def run(t,size,lanes,channels=(5,)):")
            s=rep(s,"w.group(primary,t,[5,6,7,8],pool","w.group(primary,t,list(channels),pool")
            s=rep(s,"                run(t,48,lanes)","""                run(t,48,lanes)
                record_core(t,primary,plain,rev,folder,mid,w)
            for t in range(5):
                run(t,48,lanes,[5,6,7,8])""")
            s=rep(s,"def _evaluate(ckpt,root,rev):","from night186 import record_core\n\ndef _evaluate(ckpt,root,rev):")
        compile(s,name,'exec')
        (L/name).write_text(s)
        checks[name]={'before':sha(f),'after':sha(L/name)}
    put(L/'installation.json',checks)
    print('deck',m['steps'],len(out),m['draws'],m['added_draws'],len(checks),flush=True)

if __name__=='__main__':build()
