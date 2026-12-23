"""Build a probe with existing real RGB and its corresponding target sequence, independent of the capture backlog."""
from handoff158 import *
from pathlib import Path
import numpy as np
H=G/'handoff160'
def directory(w,l):return G/f'probe160-{w}-{l}'
def materialize():
    h=G/'probe158-32-12'
    sys.path.insert(0,str(h))
    import train142 as tr,style_data152 as ds
    _,cfg=tr.prepare('probe')
    bank=ds.metadata(cfg)
    old={r['key']:r for r in read(M/'frames155/manifest.json')if r['style']in ds.STYLES}
    lookup={v:i for i,v in enumerate(bank.pairs,ds.NEW)}
    ids=[int(bank.index(i))for i in range(128)]
    ix=[];records={};seen=set()
    for i in ids:
        if i<ds.NEW:ix.append(i);continue
        j,k,hidden=bank.pairs[i-ds.NEW]
        r=bank.info[j];t=r['starts'][k]
        if r['style']=='recovery':ix.append(i);continue
        q=np.load(D/'state'/(r['key']+'.npy'))
        if r['style']=='follow':
            t=r['anchor']
            with np.load(M/'follow-bank154'/(r['group']+'.npz'))as z:
                assert np.array_equal(z['state'],q[t])
                rgb=z['rgb']
        else:
            times=old[r['key']]['starts']
            b=min(range(len(times)),key=lambda k:abs(times[k]-t))
            t=times[b]
            rgb=np.load(M/'frames155'/(r['key']+'-rgb.npy'),mmap_mode='r')[b].copy()
            with np.load(M/'frames155'/(r['key']+'.npz'))as z:assert np.array_equal(z['q'],q)
        new=lookup[(j,r['starts'].index(t),hidden)]
        assert rgb.shape==(3,240,320,3)
        ix.append(new);records[str(j)+'_'+str(t)]=rgb
    assert np.array_equal(ds.channel_index(bank)[ix],ds.channel_index(bank)[ids])
    np.savez(H/'views.npz',**records)
    write(H/'same.json',dict(ids=ix,inputs=hashlib.sha256(np.asarray(ix,dtype='<i8').tobytes()).hexdigest(),
          unique=len(set(ix)),hist=np.bincount(ds.channel_index(bank)[ix],minlength=11).tolist(),views=len(records)))
def build(w,l):
    p=directory(w,l);p.mkdir(exist_ok=True)
    original=G/f'probe158-{w}-{l}'
    for f in original.iterdir():
        if f.is_file()and f.suffix in ('.json','.py'):shutil.copy2(f,p/f.name)
    a=p/'style_data152.py';src=a.read_text()
    src=src.replace('if self.probe:ix%=128',"if self.probe:return TEST_ORDER[int(ix)%128]")
    src=src.replace('class Sources:',"""_test=Path(__file__).resolve().parent.parent/'handoff160'
TEST_ORDER=json.loads((_test/'same.json').read_bytes())['ids']
class Sources:""")
    hook="        if j not in self.arr:"
    assert src.count(hook)==1 and 'return TEST_ORDER' in src
    src=src.replace(hook,"""        if r['style']!='recovery':
            t=r['starts'][k]
            with np.load(_test/'views.npz')as z:
                self.arr[j]=({t:z[str(j)+'_'+str(t)]},np.load(self.h/'state'/(r['key']+'.npy'),mmap_mode='r'))
"""+hook)
    compile(src,a.name,'exec');write(a,src)
def prepare():
    subprocess.run([PY,'-Bu',__file__,'materialize'],cwd=B,env=dict(env(G/'probe158-32-12'),CUDA_VISIBLE_DEVICES=''),check=True)
    src=(M/'probe158.py').read_text().replace("G/f'probe158-","G/f'probe160-").replace("else:assert (D/'capture.json').is_file()","else:assert (G/'handoff160/views.npz').is_file()")
    assert 'def directory' in src and 'probe160-' in src
    write(M/'load160.py',src)
    spec=read(H/'same.json')
    for w,l in [(32,12),(64,12),(64,6)]:
        build(w,l)
        p=directory(w,l)
        subprocess.run([PY,'-Bu',M/'load160.py','images',str(w),str(l)],cwd=B,env=dict(env(p),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1'),check=True,timeout=180)
        out=read(p/'images.json')
        assert out['inputs']==spec['inputs'] and out['hist']==spec['hist'] and out['images']
    write(H/'same-ready.json',spec)
    print('same real inputs OK',spec['hist'],spec['unique'],flush=True)
if __name__=='__main__':
    if sys.argv[1]=='materialize':materialize()
    if sys.argv[1]=='start':prepare()
