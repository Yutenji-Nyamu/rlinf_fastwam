"""Count complete compressed camera triplets even while a long trajectory is still open.
This reads only the Zstd record boundaries. Image checksums are verified separately on admission.
"""
from pathlib import Path
import ctypes as ct
import mmap,json,sys,time
def read(f):return json.loads(f.read_bytes())
def count(path,probe):
    with path.open('rb')as f:
        size=f.seek(0,2)
        if size==0:return 0
        with mmap.mmap(f.fileno(),size,access=mmap.ACCESS_COPY)as view:
            head=ct.addressof(ct.c_char.from_buffer(view))
            n=i=0
            while i<size:
                step=probe(head+i,size-i)
                if step==0 or step>size-i:break
                n+=1;i+=step
            return n
def measure(d):
    lib=ct.CDLL('libzstd.so.1')
    probe=lib.ZSTD_findFrameCompressedSize
    probe.argtypes=[ct.c_void_p,ct.c_size_t];probe.restype=ct.c_size_t
    frozen=read(d/'frozen.json')
    complete=[];partial=[]
    for r in frozen['items']:
        f=d/'frames'/r['key']
        if (f/'pass.json').is_file():
            complete.append(r['n']);continue
        for name in ('rgb.tmp','rgb.zst'):
            try:
                number=count(f/name,probe)
                assert number<=r['n']
                partial.append(number);break
            except FileNotFoundError:continue
    return dict(time=time.time(),episodes=len(complete),groups=sum(complete),
        partial=len(partial),written=sum(partial),left=frozen['frames']-sum(complete)-sum(partial))
if __name__=='__main__':
    print(json.dumps(measure(Path(sys.argv[1]))))
