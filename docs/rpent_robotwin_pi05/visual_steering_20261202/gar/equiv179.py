"""Offline paired decision and re-extraction test for GAR. Do not deploy from this script."""
from offline178 import *
from collect179 import Z,rows,proposals
from equiv177 import module,branch
from decision179 import regions,direct,drawer,bypass
def load(tag):
    if tag=='h100':
        with np.load(Z/'h100.npz')as a:return [a[k]for k in ['q','l','xy','o','w','mass','z']]
    return read_batch(tag)
def verify(tag,name,finder):
    full=tag=='h100'
    iface=module(M.parent/'eval174ext/verify148.py','regression')
    ctrl=iface.Controller if full else iface.Controller50
    assert ctrl.horizon==(100 if full else 50)
    q,l,xy,o,w,mass,z=load(tag)
    data=(q,l,xy,o,w,mass,z[:,9]=='1')
    r=regions(*data)
    y=np.isin(z[:,6],['prefix','regenerated','fresh_open'])
    skip=bypass(*data)
    stats={'total':len(q),'interventions':int(y.sum()),'before':int(r['baseline'].sum()),
           'direct':int(skip.sum()),'missed':int((skip&y).sum()),'new':int((skip&~r['baseline']).sum())}
    stats['screen']={key:[int(a.sum()),int((a&y).sum())] for key,a in r.items()}
    stats['previous']=dict(collections.Counter(z[skip,4]))
    if full:
        cpu=z[:,8].astype(float)
        stats['cpu_s']={key:round(float(cpu[a].sum()),2)for key,a in [('total',np.ones(len(skip),bool)),('before',r['baseline']),('now',skip)]}
        stats['per_step']={key:[int(a.sum()),int(y[a].sum()),int(skip[a].sum()),int((y&skip&a).sum())] for key in np.unique(z[:,2])for a in [z[:,2]==key]}
        stats['reasons']=dict(collections.Counter(z[y,5]))
        valid,gap,radial,height=drawer(q,l,o)
        flags=(radial>.025)|(gap<.060)|(height>.16)
        stats['drawer']={'checks':int(valid.sum()),'intervened':int((valid&y).sum()),'flags':int((flags&valid).sum()),'detected':int((flags&valid&y).sum()),
            'distance_mm':[round(float(np.median(radial[c])*1000),2) for c in (valid&~y,valid&y)],
            'examples':[[int(z[i,0]),z[i,2],z[i,3],z[i,5],round(gap[i]*1000,1) if np.isfinite(gap[i])else None,round(radial[i]*1000,1),bool(flags[i])]for i in np.flatnonzero(valid&y)]}
        print('screen',str(stats)[:660])
    # 178 already replayed every baseline H50 proposal. Re-read all extra H50 and every H100 pass.
    needed=skip if full else skip&~r['baseline']
    pos=0;ms=[]
    for step,ch,f in (rows()if full else series(tag,M.parent/name)):
        reset=None
        for row in proposals(f):
            i=pos;pos+=1
            assert [str(row['seed']),str(row['start']),step,ch]==z[i,:4].tolist()
            if not needed[i]:continue
            assert branch(row,q[i,1:],ctrl,True)==branch(row,q[i,1:],ctrl,False)
            if reset is None:
                cam=json.loads((f.parent/'initial.json').read_bytes())['camera']
                with np.load(f.parent/'input-0000.npz')as a:reset=a['head']
            with np.load(f.parent/('input-%04d.npz'%row['start']))as a:
                head=a['head'];wrist=a['wrists'][0];state=a['state'];plan=a['actions']
            assert np.array_equal(plan,q[i,1:]) and np.array_equal(q[i,0],state)
            t=time.perf_counter()
            assert direct(reset,head,wrist,cam,finder,state,plan,bool(row.get('lift_check'))),(tag,i)
            ms.append((time.perf_counter()-t)*1000)
    assert len(ms)==needed.sum() and pos==len(q)
    stats['replayed']=len(ms)
    stats['ms50_95']=np.percentile(ms,[50,95]).round(3).tolist() if ms else []
    return stats
if __name__=='__main__':
    os.nice(14)
    ok={};finder=calibrate()
    for tag,name in [('h100','')]+list(SOURCES)+list(EXTRA):
        ok[tag]=verify(tag,name,finder)
        print(tag,ok[tag]['replayed'])
        (Z/'equiv179.json').write_text(json.dumps(ok,allow_nan=False))
