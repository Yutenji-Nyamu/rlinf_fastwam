"""Warm shared teacher pages in actual batch order. Neither training rank is restarted.

On the training host run with the existing training Python, CPU only:
    python -Bu ordered185.py OWNER_PID LABEL_ROOT
MAP_SHARED on the original inodes also serves both workers' read-only file views.
No data copy, writes to the dataset, elevated privileges, CUDA or queue changes.
"""
import concurrent.futures as cf
import ctypes as ct
import fcntl
import json
import mmap
import os
from pathlib import Path
import resource
import sys
import time
import numpy as np
from physical185 import build

M = Path(__file__).resolve().parent.parent
A = M / 'five182'
H = M.parent / 'handoff182'
P = H / 'pi185'
J = Path('/data') / Path.home().name / 'models/cabinet-clean-192/gar185-five'
GIB = 1 << 30
PAGE = mmap.PAGESIZE
ROW = 3*16*2048*2
lib = ct.CDLL(None, use_errno=True)
lib.mmap.restype = ct.c_void_p
lib.mmap.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_int, ct.c_int, ct.c_int, ct.c_long]
lib.mlock2.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_int]
lib.mincore.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p]
lib.madvise.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_int]


def read(p):
    return json.loads(p.read_bytes())


def available():
    return int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])*1024


def checked(err):
    if err:
        raise OSError(ct.get_errno(),os.strerror(ct.get_errno()))


class Segment:
    def __init__(self, path):
        self.file = path.open('rb', buffering=0)
        self.fd = self.file.fileno()
        self.size = os.fstat(self.fd).st_size
        self.ptr = lib.mmap(None,self.size,mmap.PROT_READ,mmap.MAP_SHARED,self.fd,0)
        if self.ptr == ct.c_void_p(-1).value:
            raise OSError(ct.get_errno(),'mmap')
        checked(lib.madvise(self.ptr,self.size,mmap.MADV_RANDOM))
        checked(lib.mlock2(self.ptr,self.size,1))  # MLOCK_ONFAULT
        self.bytes = np.ctypeslib.as_array((ct.c_ubyte*self.size).from_address(self.ptr))
        self.pages = self.bytes[::PAGE]
        self.resident = np.empty(len(self.pages),dtype=np.uint8)
        self.a,self.b = map(int,path.stem.split('-')[1:])
        self.offset = None

    def check(self):
        checked(lib.mincore(self.ptr,self.size,self.resident.ctypes.data))
        self.resident &= 1
        return self.resident

    def retain(self):
        # Fault only pages already present. mlock2 prevents eviction after the touch.
        ids = np.flatnonzero(self.check())
        self.pages[ids].sum(dtype=np.int64)

    def header(self):
        n = int.from_bytes(os.pread(self.fd,8,0),'little')
        assert 0<n<65536
        h = json.loads(os.pread(self.fd,n,8))['feature']
        start,end = h['data_offsets']
        assert h['shape']==[self.b-self.a,3,16,2048] and end-start==(self.b-self.a)*ROW
        self.offset=8+n+start
        assert self.offset+end-start<=self.size

    def jobs(self, ids):
        lo = self.offset+(ids-self.a)*ROW
        hi = lo+ROW
        # Coalesce adjacent missing ranges, including partially resident rows.
        mask = np.zeros(len(self.pages)+1,dtype=np.int32)
        np.add.at(mask,lo//PAGE,1)
        np.add.at(mask,(hi+PAGE-1)//PAGE,-1)
        missing = (np.cumsum(mask[:-1])>0)&(self.resident==0)
        ends = np.flatnonzero(np.diff(np.r_[False,missing,False]))
        return [(self,int(i),int(j)) for i,j in ends.reshape(-1,2)]

    def fetch(self,i,j):
        if not self.resident[i:j].all():
            size = min(j*PAGE,self.size)-i*PAGE
            assert len(os.pread(self.fd,size,i*PAGE))==size
            self.pages[i:j].sum(dtype=np.int64)
            self.resident[i:j]=1


def run(owner, root):
    lock = (P/'ordered185.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    proc = Path('/proc')/str(owner)
    identity = proc.stat().st_ino
    assert proc.stat().st_uid==os.getuid()
    assert os.fsencode(A/'start185.py') in (proc/'cmdline').read_bytes().split(b'\0')
    receipt=read(P/'labels185.json')
    files=sorted(root.glob('keys-*-*.safetensors'))
    assert len(files)==receipt['files'] and all(
        not f.is_symlink() and f.is_file() and f.stat().st_uid==os.getuid() for f in files)
    total=sum(f.stat().st_size for f in files)
    assert total==receipt['bytes'] and total<=114*GIB
    limit=resource.getrlimit(resource.RLIMIT_MEMLOCK)[0]
    assert limit==resource.RLIM_INFINITY or limit>=total+PAGE*len(files)
    start=time.time()
    last=0
    readers=6
    def alive():
        if not proc.exists() or proc.stat().st_ino!=identity or (P/'release-ordered185').exists():
            return False
        fg=read(A/'foreground.json')
        return fg['pid']==owner and fg['name'] in ('pi185_train','pi185_wait')
    def emit(state,through=0):
        nonlocal last
        last=time.time()
        rss=int(Path('/proc/self/status').read_text().split('RssFile:')[1].split()[0])
        row=dict(local=time.strftime('%m-%d %H:%M:%S'),owner=owner,pid=os.getpid(),
                 state=state,through=through,readers=readers,elapsed=round(last-start,1),
                 mapped_file_gib=round(rss/1048576,3),available_gib=round(available()/GIB,2))
        tmp=P/'ordered185.tmp'
        tmp.write_text(json.dumps(row))
        tmp.replace(P/'ordered185.json')
        print(row,flush=True)
    def safe():
        if not alive():
            emit('released')
            return False
        # On unexpected external pressure release locks, leave all cached bytes reclaimable.
        fg=read(A/'foreground.json')
        if available()<max(96,fg.get('need',0))*GIB:
            emit('pressure')
            return False
        return True
    emit('starting')
    if not safe():return
    parts=[Segment(f) for f in files]
    assert parts[0].a==0 and parts[-1].b==receipt['keys'] and all(
        a.b==b.a for a,b in zip(parts,parts[1:]))
    for part in parts:part.retain()
    emit('retained')
    bridge=build(H)
    draws=np.load(H/'joint185/draws64.npy',mmap_mode='r').reshape(-1,64)
    assert len(draws)==125000
    edges=read(H/'joint185/draws64.json')['edges']
    assert edges[0]==0 and edges[-1]==len(draws)
    def progress():
        return read(J/'train143-0.json')['step']
    at=max(progress(),read(A/'foreground.json')['at'])
    cuts=np.asarray([p.b for p in parts])
    def fetch(job):
        part,i,j=job
        part.fetch(i,j)
    def fill(jobs,through):
        nonlocal readers
        for pos in range(0,len(jobs),128):
            if not safe():return False
            # Once this and the next training part are covered, spare the disk queue.
            fg=read(A/'foreground.json')
            ahead=fg.get('phase')=='run' and through>=edges[min(fg['part']+2,len(edges)-1)]
            readers=1 if ahead else 6
            batch=jobs[pos:pos+128]
            if ahead:
                for job in batch:fetch(job)
            else:
                list(pool.map(fetch,batch))
            if time.time()-last>=15:emit('warming',through)
        return True
    with cf.ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda part:part.header(),parts))
        for part in parts:part.retain()
        emit('indexed',at)
        while at<len(draws):
            if not safe():return
            stop=min(len(draws),at+100)
            ids=np.unique(bridge.keys(np.unique(draws[at:stop])))
            ids=ids[ids>=0]
            bounds=np.r_[0,np.searchsorted(ids,cuts)]
            jobs=[]
            for i,part in enumerate(parts):
                if bounds[i+1]>bounds[i]:
                    jobs.extend(part.jobs(ids[bounds[i]:bounds[i+1]]))
            if jobs:
                if not fill(jobs,at):return
            at=stop
            if at%1000==0:emit('warming',at)
        # Also lock metadata, unused rows and the trailing partial page.
        for part in parts:
            part.retain()
            if not fill([(part,i,min(i+256,len(part.pages))) for i in range(0,len(part.pages),256)
                         if not part.resident[i:i+256].all()],at):return
        assert all(p.check().all() for p in parts)
    emit('resident',at)
    while safe():
        if time.time()-last>90:emit('resident',at)
        time.sleep(4)


if __name__=='__main__':
    run(int(sys.argv[1]),Path(sys.argv[2]).resolve(strict=True))
