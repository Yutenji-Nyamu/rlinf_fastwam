"""Read a full derived episode directly from a GAR 182 ZIP with NumPy and zstandard."""
import io,sys,hashlib,json,zipfile
import numpy as np
import zstandard as zstd

def episodes(archive):
    return [s.split('/')[0] for s in archive.namelist() if s.endswith('/metadata.json')]

def read_episode(archive,name):
    root=name+'/'
    meta=json.loads(archive.read(root+'metadata.json'))
    if meta['key']!=name:raise ValueError(name)
    def content(item):
        b=archive.read(root+item)
        if hashlib.sha256(b).hexdigest()!=meta['sha256'][item]:raise ValueError('member digest '+item)
        return b
    with np.load(io.BytesIO(content('execution.npz')),allow_pickle=False) as z:
        state={k:v for k,v in z.items()}
    def array(member):return np.load(io.BytesIO(content(member+'.npy')),allow_pickle=False)
    if not np.array_equal(state['q'],array('q')):raise ValueError('mismatched state')
    rgb=content('rgb.zst')
    offsets=array('offsets')
    signatures=array('views')
    n=meta['n']
    if len(state['q'])!=n+1 or len(state['act'])!=n or len(offsets)!=n+1 or offsets[-1]!=len(rgb):
        raise ValueError('inconsistent time series')
    decompress=zstd.ZstdDecompressor()
    def image(t):
        if not 0<=t<n:raise IndexError(t)
        left,right=offsets[t:t+2]
        data=decompress.decompress(rgb[left:right])
        if hashlib.blake2b(data,digest_size=16).digest()!=signatures[t].tobytes():raise ValueError(t)
        return np.frombuffer(data,dtype=np.uint8).reshape(3,240,320,3)
    return meta,state,image

def window(meta,state,image,t,length=160):
    if not meta['cut']<=t<meta['stop'] or length<1:raise ValueError((t,length))
    ids=t+np.arange(1,length+1)
    # q[t] is the current command state. q[t+1] is the first training target.
    return dict(text=meta['text'],rgb=image(t),q=state['q'][t],
                targets=state['q'][np.minimum(ids,meta['stop'])],valid=ids<=meta['stop'],
                events=[e for e in meta['events'] if t<e[1]<=min(t+length,meta['stop'])])

if __name__=='__main__':
    with zipfile.ZipFile(sys.argv[1])as f:
        for key in episodes(f):
            meta,state,image=read_episode(f,key)
            for t in sorted(set((meta['cut'],(meta['cut']+meta['stop'])//2,meta['stop']-1))):
                w=window(meta,state,image,t)
                assert w['valid'].sum()==min(160,meta['stop']-t)
            print(key,meta['task'],meta['style'],meta['n'],meta['stop']-meta['cut'],w['rgb'].shape,flush=True)
