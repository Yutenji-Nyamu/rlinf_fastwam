"""Check every actual draw and target location before committing GPU time."""
from pool182 import *
import tempfile
def simulate(home,mode,as_test):
    if as_test:
        info=build(home,mode,None)
        if mode=='joint':
            for r in read(A/'study.json')['items']:
                info.append(dict(paired(r),source='replayed',starts=list(range(r['cut'],r['stop']))))
            stats=read(home/'population.json')
            stats['expanded']=NEW+sum((1+(r['style']not in ['recovery','follow']))*len(r['starts'])for r in info)
            stats['starts']=BASE+sum(len(r['starts'])for r in info)
            write(home/'population.json',stats)
        event_catalog(home,info)
        drawing(home,info,32,mode)
    else:info=read(home/'dense158/manifest159.json')
    flags=np.load(home/'catalog.npy',mmap_mode='r');lengths=np.load(home/'lengths.npy')
    schedule=read(home/'draws32.json')
    ids=np.load(home/'draws32.npy')
    assert len(ids)==schedule['steps']*32
    width=32
    order=range(5 if mode=='joint'else 1)
    tags=np.zeros(len(lengths),dtype='i4')
    roles=np.zeros(len(lengths),dtype='i4')
    roles[RAW:BASE]=4
    seq=np.full(len(lengths),-1,dtype='i4')
    cursor=NEW
    for i,r in enumerate(info):
        starts=np.asarray(r['starts'])
        size=len(starts)*(1+int(r['style']in STYLES[:4]))
        section=slice(cursor,cursor+size)
        tags[section]=r['t'];roles[section]=STYLES.index(r['style']);seq[section]=i
        if r['style']=='follow':
            active=(starts[:,None]<np.array(r['goals']))&(np.array(r['goals'])<=np.minimum(starts[:,None]+H,r['stop']))
            use=active.any(1)
            when=np.min(np.where(active,np.array(r['goals']),10**8),axis=1)
            windows=np.flatnonzero(use)
            assert np.all(flags[cursor+windows,when[windows]-starts[windows]-1,COLUMNS.index(r['col'])]==2)
        cursor+=size
    assert cursor==len(lengths)
    rows=[]
    for k in order:
        loc=ids[tags[ids]==k]
        def recent(r):return r.get('seed',-1)>=100000 if k else (r['key'].startswith(('90000-','100000-','93000-')))
        captured=set(seq[loc])
        actual=[i for i,r in enumerate(info)if r['t']==k and r['style']=='recovery' and recent(r)]
        rows.append(dict(t=k,name=tasks[k],n=len(loc),by_role={role:int((roles[loc]==s).sum())for s,role in enumerate(STYLES)},
            from_policy=len(actual),selected_policy=len(set(actual)&captured),recovery_draws_from_policy=int(np.isin(seq[loc],actual).sum()),
            branches=len({info[i]['key']for i in captured if i>=0 and info[i]['style']=='follow'}),
            valid_mean=round(float(lengths[loc].mean()),3),full=int((lengths[loc]==H).sum())))
        assert len(loc)==schedule['steps']*32//len(order)
        assert rows[-1]['by_role']==schedule['tasks'][k]['by_role']
    histogram=np.zeros((5,21),dtype='i8');bins=np.zeros((5,3),dtype='i8')
    totals=np.zeros((5,5),dtype='f8')
    stats=[]
    for q,(lo,hi) in enumerate(zip(schedule['edges'],schedule['edges'][1:])):
        begin=histogram.copy()
        for step in range(lo,hi):
            index=ids[step*width:(step+1)*width]
            active=flags[index];span=lengths[index];tick=np.arange(H)[None,:]<span[:,None]
            mask=np.empty((width,H,14),bool)
            for rank in (0,1):
                mask[rank::2]=targets((flags,lengths),index[rank::2],1000,rank,step)
            bits=mask[...,COLUMNS]
            assert not np.any(bits[active==2]==0)and not mask[~tick].any()
            count=bits.sum((1,2));assert max(count)<=20
            np.add.at(histogram,(tags[index],count),1)
            z,yy,col=np.where(active==2)
            np.add.at(bins,(tags[index[z]],np.searchsorted([50,100],yy+1)),1)
            local=bits.astype('f')
            for d,v in [(1,.75),(2,.25)]:
                np.maximum(local[:,d:],bits[:,:-d]*np.float32(v),out=local[:,d:])
                np.maximum(local[:,:-d],bits[:,d:]*np.float32(v),out=local[:,:-d])
            extra=((local*tick[...,None]).sum(1)*np.array([6,6,1,1])).sum(1)
            force=(active==2).sum((1,2))
            np.add.at(totals,tags[index],np.stack((span,extra,force,count,extra/(span*14.+extra)),axis=-1))
        stats.append(dict(edge=hi,counts=(histogram-begin).sum(0).tolist()))
    for r in rows:
        k=r['t'];n,e,m,g,avg=totals[k]
        r.update(by_k=histogram[k].tolist(),semantic_by_lead=bins[k].tolist(),mandatory=int(m),
                 extra_pct=round(100*avg/r['n'],5),relative_pct=round(100*e/(14*n),5),per100=round(100*g/n,4))
    length,extra,yes,num,avg=totals.sum(0)
    report=dict(by_task=rows,n=len(ids),preview=as_test,batch=width,horizon=H,seed=1000,cache=schedule['locality'],
                means=dict(guide_points=round(num/len(ids),3),extra_pct=round(100*avg/len(ids),5),relative_pct=round(100*extra/(14*length),4),
                          guide_per100=round(100*num/length,3),mean_actions=round(length/len(ids),4)),
                hist=histogram.sum(0).tolist(),parts=stats,protected=int(yes),missing=0,padding=0)
    print(report['means'],report['hist'],report['protected'])
    for r in rows:print(r['t'],r['branches'],r['selected_policy'],r['from_policy'],r['valid_mean'])
    write(A/f'sampling-{mode}-{"draft" if as_test else "admitted"}.json',report)
if __name__=='__main__':
    sys.path.insert(0,str(G/'train174-32-12'))
    sys.path.append(str(G.parents[2]/'rlinf/docs/rpent_robotwin_pi05/visual_steering_20261202/gar'))
    mode=sys.argv[1];assert mode in ('joint','single')
    if '--draft'in sys.argv:
        with tempfile.TemporaryDirectory(dir=A)as temp:simulate(Path(temp),mode,True)
    else:simulate(W/mode,mode,False)
