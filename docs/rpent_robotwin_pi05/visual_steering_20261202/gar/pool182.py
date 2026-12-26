"""Freeze a full-episode registry. Build the draw stream separately from the cache resident set."""
from world182 import *
from select182 import events
from ordertext182 import paired
from guide182 import H,COLUMNS,extrapolate,targets
from collections import defaultdict,Counter
import hashlib
A=Path(__file__).resolve().parent
F=A.parent/'round181order'
G=A.parents[1]
W=G/'handoff182'
BASE=20080;RAW=13460;NEW=BASE+RAW
STYLES=['normal','fast','careful','lift_high','recovery','follow']
def build(dst,mode,manifest):
    d=dst/'dense158';d.mkdir(exist_ok=True,parents=True)
    prev=F/read(F/'next.json')['default']
    if mode!='smoke':assert prev.name=='pool604' and read(prev/'verified.json')['checked_order_starts']==20323
    for name in ['bank148.json','speed152.json','bank148']:
        f=dst/name
        if not f.exists():f.symlink_to(prev/name)
        assert f.resolve()==(prev/name).resolve()
    info=[dict(r,t=0,source='drawer',folder=str(prev/'dense158'/r['key']))for r in read(prev/'dense158/manifest159.json')]
    if mode!='single':
        for t in range(1,5):
            for i in range(50):
                p=root(t,i);r=read(p/'meta.json')
                assert read(p/'aligned.json')['starts']==r['n']
                q=np.load(p/'q.npy',mmap_mode='r')
                info.append(dict(t=t,episode=i,key=f'{t}-{i:02}-base',text=r['text'],seed=r['seed'],style='normal',
                                 folder=str(p),source='official',events=events(q,t),stop=r['n'],cut=0,n=r['n'],starts=list(range(r['n']))))
        if manifest:
            for r in read(A/manifest)['items']:
                p=A/'frames'/r['key']
                if mode=='smoke'and not(p/'pass.json').exists():continue
                x=read(p/'pass.json')
                assert x['control']==r['control'] and x['frames']==r['n'] and x['stable'] and x['success']
                assert x['qerr']<1e-5 and x['werr']<1e-5 and (p/'rgb.zst').stat().st_size==x['bytes']
                assert x['style']==r['style']
                info.append(dict(paired(r),source='replayed',folder=str(p),sha256=x['sha256'],starts=list(range(r['cut'],r['stop']))))
    assert len({r['key']for r in info})==len(info)
    starts=sum(len(r['starts'])for r in info)+BASE
    write(d/'manifest159.json',info)
    summary=dict(mode=mode,drawer=prev.name,episodes=len(info)+108,starts=starts,expanded=NEW+sum((1+(r['style']not in ['recovery','follow']))*len(r['starts'])for r in info))
    for i in range(5):
        count=Counter(r['style']for r in info if r['t']==i)
        if not i:count.update(normal=50,recovery=58)
        summary[tasks[i]]=count
    write(dst/'population.json',summary)
    print(summary,flush=True)
    return info
def event_catalog(dst,info):
    from label114 import labels
    def points(x):
        if isinstance(x,dict):return [(t,c)for c,g in zip(COLUMNS,labels(x))for t,name in g]
        return [(a[-2],a[-1])for a in x]
    size=read(dst/'population.json')['expanded']
    cells=np.lib.format.open_memmap(dst/'catalog.npy',mode='w+',shape=(size,H,4),dtype='uint8')
    lens=np.empty(size,dtype='int16')
    active=0;off=0;recovered=Counter()
    def add(times,stop,events,dup=1,obligation=None,col=None):
        nonlocal off,active
        times=np.repeat(times,dup)
        ends=np.minimum(stop-times,H);assert ends.min()>0
        lens[off:off+len(times)]=ends
        for when,c in points(events):
            u=when-times-1;loc=np.flatnonzero((0<=u)&(u<ends))
            cells[off+loc,u[loc],COLUMNS.index(c)]=1
        if obligation is not None:
            u=obligation-times-1;loc=np.flatnonzero((0<=u)&(u<ends))
            cells[off+loc,u[loc],COLUMNS.index(col)]=2;active+=len(loc)
        off+=len(times)
    rows=read(G/'train174-32-12/mix143.json')['all']
    for row in rows:
        (a,b),=row['spans'];add(np.arange(a,b),b,row['events'])
    assert off==20068
    add(np.zeros(12,int),50,[(12,6),(24,0),(40,0)])
    cells[BASE:NEW]=cells[:RAW];lens[BASE:NEW]=lens[:RAW];off=NEW
    for r in info:
        times=np.asarray(r['starts']);end=r['stop']
        dup=1+(r['style']not in ('recovery','follow'))
        goal=None;c=None
        if r['style']=='follow':
            c=r['col']
            substitute=np.asarray(r.get('guide',np.zeros(len(times))),dtype='int32')
            goal=extrapolate(times,end,r['goals'],substitute)
            visible=0
            for k in r['goals']:
                ok=(times>=k-H)&(times<k)&(k<=end)
                assert np.all(goal[ok]>times[ok])
                visible+=int(ok.sum())
            recovered[tasks[r['t']]]+=visible
        add(times,end,r.get('events')or r.get('targets')or [],dup,goal,c)
    assert off==size
    cells.flush();np.save(dst/'lengths.npy',lens)
    print('catalog',size,'forced',active,'semantic',dict(recovered),flush=True)
def drawing(dst,info,width,mode,preview=False,probe_steps=None):
    # The cache never changes a sample. First freeze a task-balanced stream, then derive its exact working set.
    from budget182 import length,JOINT_PARTS,JOINT_PASSES
    nsteps=length(mode)
    if probe_steps is not None:
        assert preview and mode=='joint'
        nsteps=probe_steps
    rng=np.random.default_rng(182)
    n=128 if mode=='smoke'else nsteps*width
    tasked=np.arange(n,dtype='int32')%(1 if mode=='single' else 5);rng.shuffle(tasked)
    style=np.searchsorted([16,32,48,64,80,100],rng.integers(100,size=n),side='right')
    offset=NEW
    bins=defaultdict(list);groups=defaultdict(list)
    for j,r in enumerate(info):
        k=r['t'];n0=len(r['starts']);s=STYLES.index(r['style']);mul=1+(s<4)
        low=0;count=n0
        if s==5:
            low=max(r['starts'][0],min(r['goals'])-H)
            last=min(r['focus'][1],r['starts'][-1],min(r['goals'])-1)
            assert low<=last,(r['key'],low,last)
            count=last-low+1;low-=r['starts'][0]
            groups[(k,r['group'])].append(j)
        bins[k,s].append([offset,n0,low,count,j]);offset+=n0*mul
    assert offset==read(dst/'population.json')['expanded']
    out=np.full(n,-1,dtype='int32');chosen=np.full(n,-1,dtype='int32')
    stratum=np.zeros(n,dtype='int32')
    for k in np.unique(tasked):
        for s in range(6):
            ix=np.flatnonzero((tasked==k)&(style==s));num=len(ix)
            if not num:continue
            if k and not bins[k,s]:
                assert mode=='smoke';style[ix]=0
                out[ix]=rng.choice([r[0]for r in bins[k,0]],num)+rng.integers(120,size=num)*2
                continue
            if k==0 and s==0:
                out[ix]=rng.integers(RAW,size=num)+BASE*(rng.random(num)>.05)
                stratum[ix]=out[ix]>=BASE
                continue
            data=np.asarray(bins[k,s],dtype='int32')
            if k==0 and s==4:
                old=np.c_[np.arange(RAW,20068),np.ones(6608),np.zeros(6608),np.ones(6608),-np.ones(6608)]
                data=np.concatenate([data,old.astype('int32')])
            if s==5:
                # Uniform scene/operation groups, then uniform valid branches.
                sizes=Counter(info[j]['group']for j in data[:,4]);weights=np.array([1./sizes[info[j]['group']]for j in data[:,4]])
            elif s==4:weights=data[:,1].astype(float)
            else:weights=np.ones(len(data))
            starts,lengths,front,span,idx=data[rng.choice(len(data),num,p=weights/weights.sum())].T
            if s==5:
                focus=rng.random(num)<.50
                stratum[ix]=focus
                loc=np.where(focus,front+rng.integers(span),rng.integers(lengths))
            elif s==4:
                loc=np.where(rng.random(num)<.25,0,rng.integers(lengths))
            else:
                loc=2*rng.integers(lengths)+(rng.random(num)<.05)
            chosen[ix]=idx;out[ix]=starts+loc
            if s==4:stratum[ix]=loc==0
            if s<4:stratum[ix]=loc%2
    assert 0<=out.min()and out.max()<offset
    if mode!='smoke':
        # Preserve the original scene as well as the episode for the sources predating the dense loader.
        old=np.flatnonzero(chosen<0)
        offset0=np.cumsum([x['spans'][0][1]-x['spans'][0][0] for x in read(G/'train174-32-12/mix143.json')['all']])
        assert offset0[-1]==20068
        chosen[old]=-2-np.searchsorted(offset0,out[old]%BASE,side='right')
        # Keep the lead distance bucket of every decisive target unchanged at every update.
        flags=np.load(dst/'catalog.npy',mmap_mode='r')
        area=np.zeros(offset,dtype='i1')
        for start in range(0,offset,12000):
            m=(flags[start:start+12000]==2).any(2)
            area[start:start+len(m)]=np.where(m.any(1),1+np.searchsorted([50,100],m.argmax(1)+1),0)
        stratum+=2*area[out]
    if preview:return out,tasked,style,chosen,stratum
    stats=dict(batch=width,steps=nsteps,source=mode,draws=n,distinct=len(np.unique(out)),tasks=[dict(name=tasks[k],
              by_role={role:int(np.sum((tasked==k)&(style==s)))for s,role in enumerate(STYLES)})for k in range(5)])
    slots=[]
    lens=np.load(dst/'lengths.npy')
    stats['mean_valid']=float(lens[out].mean())
    edges=[0,nsteps]
    if mode!='smoke':
        from locality182 import reorder,report
        assert width==32
        request=(out,tasked,style,chosen,stratum)
        parts,passes=(JOINT_PARTS,JOINT_PASSES)if mode=='joint'else (8,2)
        out,edges=reorder(request,width,parts,passes)
        stats['locality']=report(request,width,out,edges,lens)
        edges=edges.astype(int).tolist()
        stats['source_sha256']=hashlib.sha256(request[0].tobytes()).hexdigest()
        assert stats['locality']['keys']==stats['distinct']
        assert stats['mean_valid']==float(lens[out].mean())
    np.save(dst/f'draws{width}.npy',out)
    # The schedule, role, channel, noise and motion targets keep their original keys.
    # Collapse only identical frozen prefix values, independently in every lease.
    from compact182 import aliases,mapping
    alias=aliases(info,A/'prefix-hashes',offset,NEW) if mode!='smoke'else np.arange(offset,dtype=np.int32)
    stats['draw_sha256']=hashlib.sha256(out.astype('<i4').tobytes()).hexdigest()
    stats['unique_slots_before']=[]
    for part,(lo,hi)in enumerate(zip(edges,edges[1:])):
        context=dst/'active'/f'{width}-{part}';context.mkdir(parents=True,exist_ok=True)
        draw=out[lo*width:hi*width]
        order,keys,active=mapping(draw,alias)
        stats['unique_slots_before'].append(active)
        np.save(context/'slots.npy',keys)
        np.save(context/'order.npy',order)
        size=round(len(order)*(17842176+3145728+36)/2**30,3)
        rec=dict(version=182,source='pixels',batch=width,part=part,lo=lo,hi=hi,slots=len(order),active=active,gib=size,
                 sha=hashlib.sha256((context/'slots.npy').read_bytes()).hexdigest())
        slots.append([len(order),size]);write(context/'map.json',rec)
    stats.update(edges=edges,maps=slots,cache_slots=sum(r[0]for r in slots),max_gib=max(r[1]for r in slots))
    write(dst/f'draws{width}.json',stats);print('schedule',width,nsteps,stats['mean_valid'],stats['cache_slots'],stats['max_gib'],flush=True)
if __name__=='__main__':
    sys.path.insert(0,str(G/'train174-32-12'))
    sys.path.append(str(G.parents[2]/'rlinf/docs/rpent_robotwin_pi05/visual_steering_20261202/gar'))
    mode=sys.argv[1];dst=W/mode
    assert mode in ('smoke','joint','single')
    info=build(dst,mode,sys.argv[2] if len(sys.argv)>2 else None)
    event_catalog(dst,info)
    for width in ([32,64] if mode=='smoke' else [int(sys.argv[3])]):drawing(dst,info,width,mode)
