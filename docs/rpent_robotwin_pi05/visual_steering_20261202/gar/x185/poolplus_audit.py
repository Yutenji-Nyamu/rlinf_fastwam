"""Read-only target provenance and native EE agreement on the preserved 2799-row source pool."""
from poolplus186 import *
import pyarrow.parquet as pq
from collections import Counter

sys.path[:0]=[str(M/'x186'),str(M/'five182')]
import xdata,xmodel


def compare(q,issued,fk):
    assert q.shape==issued.shape and q.ndim==2 and q.shape[1]==14
    dq=np.abs(q-issued).reshape(-1,2,7)
    a,b=[fk.ee(v) for v in (q,issued)]
    def by_arm(x):return x.reshape(-1,2,8)
    ea,eb=by_arm(a),by_arm(b)
    angle=2*np.arccos(np.clip(np.abs((ea[:,:,3:7]*eb[:,:,3:7]).sum(-1)),0.,1.))*180/np.pi
    xyz=1000*np.linalg.norm(ea[:,:,:3]-eb[:,:,:3],axis=2)
    u,v=[xmodel.encode(z)[:,[9,19]] for z in (a,b)]
    return dict(arm_rad=dq[:,:,:6].max(2),grip=np.abs(u-v),flip=np.logical_xor(u>.7,v>.7),mm=xyz,deg=angle)


def summarize(parts):
    out={'trajectories':len(parts),'control_steps':sum(len(r['flip'])for r in parts)}
    for field in parts[0]:
        v=np.concatenate([r[field]for r in parts])
        if field=='flip':
            out['opposite_jaws']=int(v.sum())
            continue
        threshold={'arm_rad':1e-5,'grip':1e-5,'mm':1.,'deg':.5}[field]
        group=np.array([r[field].max(initial=0.)for r in parts])
        out[field]=dict(threshold=threshold,steps=int((v>threshold).any(1).sum()),
            hands=int((v>threshold).sum()),episodes=int((group>threshold).sum()),
            median_episode_max=float(np.median(group)),p95_episode_max=float(np.percentile(group,95)),
            peak=float(v.max(initial=0.)))
    return out


def audit():
    sources=read(SRC/'sources.json')
    rows=read(H/'joint185/dense158/manifest159.json')
    assert len(sources)==E and len(rows)+108==E
    fk=xdata.FK(SRC/'kinematics.npz')
    lookup=np.load(SRC/'lookup.npy',mmap_mode='r')
    act=np.load(SRC/'actions.npy',mmap_mode='r')
    prop=np.load(SRC/'proprio.npy',mmap_mode='r')
    valid=np.flatnonzero(lookup[:,3]>=0)
    physical=np.empty(N,dtype=np.int32)
    physical[lookup[valid,3]]=valid
    assert np.array_equal(lookup[physical,3],np.arange(N))
    edges=np.r_[0,1+np.flatnonzero(np.diff(lookup[physical,0])),N]
    counts=Counter()
    by={}
    for i,(kind,path) in enumerate(sources):
        file=Path(path)
        lo,hi=edges[i:i+2]
        idx=physical[lo:hi]
        times=lookup[idx,1]
        assert (lookup[idx,0]==i).all()
        if kind=='parquet':
            tab=pq.read_table(file,columns=['observation.state','action'],use_threads=False)
            s,b=[np.asarray(tab[c].to_pylist(),dtype='f4')[times] for c in ('observation.state','action')]
        else:
            row=rows[i-108]
            assert row['source']==kind and row['starts']==times.tolist()
            q=np.load(file/'q.npy',mmap_mode='r')
            s,b=q[times],q[times+1]
            if kind in ('replayed','drawer'):
                key='commands' if kind=='drawer' else 'act'
                with np.load(file/'execution.npz') as z:
                    commands=z[key]
                    assert times[-1]<len(commands)
                    issued=commands[times]
                group='drawer' if kind=='drawer' else ('recovery185' if i>=2713 else 'replay182')
                by.setdefault(group,[]).append(compare(b,issued,fk))
            else:assert kind=='official'
        counts[kind]+=len(times)
        assert np.array_equal(xmodel.encode(fk.ee(s)),prop[idx]),i
        assert np.array_equal(xmodel.encode(fk.ee(b)),act[lo:hi]),i
    assert sum(counts.values())==N
    out=dict(episodes=len(sources),starts=counts,exact_state_and_goal=N,summary={})
    for group,data in by.items():
        result={}
        for part,sl in (('full',slice(None)),('nonterminal',slice(None,-1)),('terminal',slice(-1,None))):
            result[part]=summarize([{k:x[sl]for k,x in row.items()}for row in data])
        out['summary'][group]=result
        print(group,[(part,vals['control_steps'],vals['arm_rad']['steps'],vals['grip']['steps'],
              vals['opposite_jaws'],vals['mm']['steps'],vals['deg']['steps'])for part,vals in result.items()])
    save(BASE/'poolplus_provenance.json',out)
    print(dict(counts))


if __name__=='__main__':audit()
