"""One cache segment at a time. Fold rows only for identical RGB, state, prompt and style."""
from pathlib import Path
import hashlib,os,numpy as np,sys,json,time,contextlib
from switch155 import M,G,read,write
D=M/'dense158'
W=G/'handoff159'
NEW=33540
BASE=20080
RAW=13460
N=156477
def plan(width,part,actual):
    h=W/('active' if actual else 'planning')/f'{width}-{part}'
    h.mkdir(parents=True,exist_ok=True)
    n=3 if width==32 else 4
    assert 0<=part<n
    info=read(D/'manifest159.json')
    keys=np.full(N,-1,dtype=np.int64)
    pos=NEW
    book={}
    def slot(key):
        return book.setdefault(key,len(book))
    if width==64:
        # New numerical width uses a separate cold bank; old B32 entries remain unchanged.
        focus=set(read(W/'focus.json'))
        assert len(focus)==16
        for i in range(NEW):
            if (i-BASE if i>=BASE else i)%n==part or i in focus:
                keys[i]=slot(('base',i))
    if actual:
        with np.load(D/'pixel-index158.npz')as z:pix={k:z[k]for k in z}
    else:
        from plan158 import commands
    for r in info:
        times=r['starts']
        style=r['style']
        if style=='recovery':
            for t in times:
                keys[pos]=slot(('rec',pos))
                pos+=1
            continue
        k=r['key']
        mul=1 if style=='follow' else 2
        if not actual:
            prefix=hashlib.sha256(str(r['seed']).encode())
            a=commands(r)
            state=np.load(D/'state'/(k+'.npy'))
            for act in a[:times[0]]:prefix.update(np.asarray(act,'<f8').tobytes())
        for i,t in enumerate(times):
            include=(t+r['seed'])%n==part
            if style=='follow':
                edge,end=r['focus']
                # A few three-frame decision regions have no fourth residue.
                if t==edge and (part-edge-r['seed'])%n>end-edge:include=True
            if include:
                if actual:
                    tokens=pix[k][i,1:]
                    assert len(tokens)==mul
                else:
                    u=(prefix.digest(),state[t].tobytes(),r['text'])
                    tokens=[(u,'')] if mul==1 else [(u,style),(u,'')]
                for tag in tokens:
                    keys[pos]=slot(tag)
                    pos+=1
            else:pos+=mul
            if not actual:prefix.update(np.asarray(a[t],'<f8').tobytes())
    assert pos==N
    slots,ids=np.unique(keys,return_index=True)
    assert np.array_equal(slots,np.arange(-1,len(book)))
    assert np.array_equal(keys[ids[1:]],np.arange(len(book)))
    np.save(h/'slots.npy',keys.astype('int32'))
    np.save(h/'order.npy',ids[1:])
    data=dict(version=159,source='pixels' if actual else 'planning',batch=width,part=part,
        slots=len(book),active=int((keys>=0).sum()),gib=round(len(book)*(17842176+3145728+36)/2**30,3),
        sha=hashlib.sha256((h/'slots.npy').read_bytes()).hexdigest())
    write(h/'map.json',data)
    return h
def available():
    return int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])/2**20
@contextlib.contextmanager
def lease(h,trial=False):
    spec=read(h/'map.json')
    assert trial or spec['source']=='pixels'
    assert available()>spec['gib']+60 or trial
    handles=[]
    try:
        for name,size in [('features',3145728),('ready',3),('data',17842176),('index',33)]:
            import ctypes
            open_ram=ctypes.CDLL(None,use_errno=True).memfd_create
            fd=open_ram(('gar159-'+name).encode(),1)
            if fd<0:raise OSError(ctypes.get_errno(),os.strerror(ctypes.get_errno()))
            handles.append(fd)
            os.ftruncate(fd,spec['slots']*size)
            s=os.fstat(fd)
            spec[name]=[f'/proc/{os.getpid()}/fd/{fd}',s.st_dev,s.st_ino,s.st_size]
        spec.update(pid=os.getpid(),started=time.time(),available_gib=available())
        write(h/'lease.json',spec)
        yield spec
    finally:
        for fd in handles:os.close(fd)
def allmaps(actual):
    summary=[]
    for width,n in [(32,3),(64,4)]:
        union=np.zeros(N,bool)
        for part in range(n):
            h=plan(width,part,actual)
            union|=np.load(h/'slots.npy')>=0
            summary.append(read(h/'map.json'))
        assert union[NEW if width==32 else 0:].all()
    write(M/('slots159.json'if actual else 'estimate159.json'),summary)
    print('RAM GiB',[(x['batch'],x['part'],x['gib']) for x in summary],flush=True)
if __name__=='__main__':allmaps(sys.argv[1]=='pixels')
