"""Count episode starts, supervised actions and guide contexts for the budgets actually discussed."""
from pool182 import *
from budget182 import JOINT
import tempfile

def profile(home,info,official):
    n=read(home/'population.json')['expanded']
    lengths=np.load(home/'lengths.npy')
    assert len(lengths)==n
    # Collapse prompt-on and prompt-off for the same trajectory time.
    start=np.full(n,-1,dtype='i4')
    start[:20068]=np.arange(20068)
    start[BASE:NEW]=np.arange(RAW)
    idx=NEW
    end=20068
    channels=[]
    for lo,hi,t,s in [(0,RAW,0,0),(RAW,20068,0,4)]:
        channels.append(np.full(hi-lo,t*10+s,dtype='i2'))
    for r in info:
        a=np.asarray(r['starts'])
        assert np.all(np.diff(a)==1) and a[-1]+1==r['stop'],r['key']
        code=r['t']*10+STYLES.index(r['style'])
        size=len(a)
        mul=1+int(r['style']in STYLES[:4])
        channels.append(np.full(size,code,dtype='i2'))
        start[idx:idx+mul*size]=end+np.arange(size*mul)//mul
        idx+=mul*size;end+=size
    assert idx==n and end+12==read(home/'population.json')['starts']
    codes=np.concatenate(channels)
    flags=np.load(home/'catalog.npy',mmap_mode='r')
    active=np.zeros(end,dtype='i1')
    for i in range(0,n,10000):
        values=flags[i:i+10000]
        focus=(values==2).any(2)
        loc=start[i:i+len(values)]
        ok=loc>=0
        distance=focus.argmax(1)+1
        active[loc[ok]]=np.where(focus.any(1),1+(distance>50).astype('i1')+(distance>100).astype('i1'),0)[ok]
    def count(ids):
        heat=np.bincount(ids,minlength=n)
        visited=np.where(heat>0)[0]
        different=start[visited]
        assert np.min(different)>=0
        times=np.bincount(different,weights=heat[visited],minlength=end).astype('i4')
        delta=np.bincount(different,minlength=end+1)-np.bincount(different+lengths[visited],minlength=end+1)
        cover=np.cumsum(delta)[:end]
        assert min(cover)>=0
        def row(mask):
            visits=times[mask]
            return dict(starts=len(visits),seen=int((visits>0).sum()),seen5=int((visits>=5).sum()),
                     actions=int((cover[mask]>0).sum()),windows=int(visits.sum()),
                     median=float(np.median(visits)),p10=float(np.percentile(visits,10)),
                     p90=float(np.percentile(visits,90)))
        return dict(combined=row(codes>=0),tasks=[row(codes//10==t)for t in range(5)],
             roles={s:row(codes%10==i) for i,s in enumerate(STYLES)},
             targets=[row(active==k)for k in (1,2,3)])
    out={}
    if official:
        ids=np.load(home/'draws32.npy')
        out[str(JOINT)]=count(ids)
        out['official_first_half']=count(ids[:JOINT//2*32])
    else:
        for m in (15000,150000,JOINT):
            ids=drawing(home,info,32,'joint',True,probe_steps=m)[0]
            out[str(m)]=count(ids)
            print(m,out[str(m)]['combined'],flush=True)
            if m==JOINT:out['official_first_half']=count(ids[:JOINT//2*32])
    assert out[str(JOINT)]['combined']['starts']==599683
    if official:
        prev=read(A/'coverage-starts-draft.json')
        assert all(v==prev[k] for k,v in out.items())
    write(A/('coverage-starts-'+('actual' if official else 'draft')+'.json'),out)

def draft(home):
    info=build(home,'joint',None)
    for r in read(A/'study.json')['items']:
        info.append(dict(paired(r),source='replayed',starts=list(range(r['cut'],r['stop']))))
    stats=read(home/'population.json')
    stats['expanded']=NEW+sum((1+(r['style']not in ['recovery','follow']))*len(r['starts'])for r in info)
    stats['starts']=BASE+sum(len(r['starts'])for r in info)
    write(home/'population.json',stats)
    event_catalog(home,info)
    profile(home,info,False)
if __name__=='__main__':
    sys.path.insert(0,str(G/'train174-32-12'))
    sys.path.append(str(G.parents[2]/'rlinf/docs/rpent_robotwin_pi05/visual_steering_20261202/gar'))
    if '--draft'in sys.argv:
        with tempfile.TemporaryDirectory(dir=A)as path:draft(Path(path))
    else:profile(W/'joint',read(W/'joint/dense158/manifest159.json'),True)
