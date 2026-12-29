"""Prepare a new X186 recovery deck with immutable physical IDs and append-only sources.

Run under the X186 Python, in review146/xplus186. No CUDA, training or queue access.
"""
from pathlib import Path
import hashlib,json,os,sys,time
import numpy as np

BASE=Path(__file__).resolve().parent
M=BASE.parent
G=M.parent
H=G/'handoff182'
SRC=H/'x186'
STORE=Path.home()/'gar183'
OLD=STORE/'omni185-fp16'
DATA=H/'recoverwide'
N=617684
L=824493
E=2799
read=lambda p:json.loads(p.read_bytes())


def save(p,obj):
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix('.tmp.'+str(os.getpid()))
    tmp.write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=1,allow_nan=False))
    tmp.replace(p)


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4<<20),b''):h.update(block)
    return h.hexdigest()


def dirs(name):
    assert name in ('seed','full')
    return H/'poolplus186'/name, STORE/'poolplus186'/name


def link(file,target):
    if not file.is_symlink():
        file.parent.mkdir(parents=True,exist_ok=True)
        file.symlink_to(target.resolve(strict=True))
    assert file.samefile(target)


def claims(name):
    from poolplus_variant import folder,replace
    path=DATA/('pool.json' if name=='full' else 'seed.json')
    doc=read(path)
    extra=doc['items']
    assert doc['independent'] and len({r['key']for r in extra})==len(extra)>0
    assert sum(len(r['starts'])for r in extra)==doc['starts']
    if name=='full':
        base=read(DATA/'seed.json')['items']
        assert extra[:len(base)]==base
        extra=replace(extra,camera=True)
    for r in extra:
        d=Path(r['folder'])
        assert d==folder(r)
        assert r['success'] and r['stable'] and r['source']=='replayed' and r['style']=='recovery'
        assert r['starts']==list(range(r['cut'],r['n'])) and r['n']==r['stop']==r['frames']
        receipt=read(d/'pass.json')
        assert all(receipt[k]==r[k] for k in ('key','seed','n','cut','sha256','control','task','text','stable','success'))
        assert r['drift']<1e-5 and (d/'rgb.zst').stat().st_size==r['bytes'] and sha(d/'rgb.zst')==r['sha256']
        assert d.resolve().stat().st_dev in (Path.home().stat().st_dev,BASE.stat().st_dev)
    return extra,sha(path)


def merge(name,*,rehearsal=None):
    from poolplus_variant import KEY,OLD_KEY,CONTROL,BEFORE,location
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    t=time.monotonic()
    if rehearsal is None:
        home,_=dirs(name)
        extra,fingerprint=claims(name)
    else:
        home,extra=rehearsal
        assert name=='rehearsal' and home.resolve().parent==BASE and home.name.startswith('rehearsal-')
        fingerprint=sha(DATA/'frozen.json')
    # The 3-episode seed receipt stays reproducible. Full admission, including
    # the same three seed episodes, always uses the sent action after takeover.
    source='registered' if name=='seed' else 'issued'
    joint=home/'joint185'
    dest=home/'x186'
    joint.mkdir(parents=True,exist_ok=True)
    dest.mkdir(exist_ok=True)
    if (dest/'prepared.json').is_file():
        prior=read(dest/'prepared.json')
        assert prior['extra_sha256']==fingerprint and prior.get('new_action_source','registered')==source
        if source=='issued':
            assert prior['replacement']['key']==KEY and prior['replacement']['control']==CONTROL
            assert sha(dest/'actions.npy')==prior['actions_sha256']
            assert sha(dest/'proprio.npy')==prior['proprio_sha256']
        print('already built',read(dest/'prepared.json'))
        return
    assert not (dest/'run').exists()
    sys.path[:0]=[str(M/'x186'),str(M/'pi185'),str(M/'five182'),str(M)]
    sys.path.append(str(G.parents[2]/'rlinf/docs/rpent_robotwin_pi05/visual_steering_20261202/gar'))
    from xdata import FK
    from xmodel import encode
    from recoverwide_action import aligned
    from schedule import pool
    from pi185.fk185 import collaboration
    # Preserve all base manifests and old IDs. The old physical mapper checks
    # base182 + admitted extra, so the compatible manifest contains 86 + delta.
    for rel in ('joint/dense158/manifest159.json','x185/lookup.npy','x185/sources.json','x185/prompts.json',
                'pi185/physical.npy','pi185/ordered185.json'):
        link(home/rel,H/rel)
    for rel in ('base','kinematics.npz'):
        link(dest/rel,SRC/rel)
    admission=read(H/'recovery185/pi185-candidate.json')
    base=read(H/'joint185/dense158/manifest159.json')
    assert len(base)+108==E and base==read(home/'joint/dense158/manifest159.json')+admission['items']
    rows=base+extra
    assert len(set(r['key'] for r in rows))==len(rows)
    new=sum(len(r['starts'])for r in extra)
    admitted=admission['items']+extra
    save(home/'recovery185/pi185-candidate.json',dict(count=len(admitted),starts=admission['starts']+new,
        items=admitted,original_sha256=sha(home/'joint/dense158/manifest159.json'),extra_sha256=fingerprint))
    pop=read(H/'joint185/population.json')
    assert (pop['starts']-12,pop['expanded'],pop['episodes'])==(N,L,E)
    pop['episodes']+=len(extra)
    pop['starts']+=new
    pop['expanded']+=new
    for r in extra:
        assert r['task']==pool.tasks[r['t']]
        pop[r['task']]['recovery']+=1
    save(joint/'population.json',pop)
    save(joint/'dense158/manifest159.json',rows)
    pool.event_catalog(joint,rows)
    for f in ('lengths.npy','catalog.npy'):
        a,b=[np.load(p/f,mmap_mode='r') for p in (H/'joint185',joint)]
        assert np.array_equal(a,b[:L]) and len(b)==L+new
    src=read(SRC/'prepared.json')
    assert src['episodes']==E and src['starts']==N and src['windows']==7680000
    old=lambda name:np.load(SRC/(name+'.npy'),mmap_mode='r')
    tables,states,actions=[old('lookup')],[old('proprio')],[old('actions')]
    prompts=read(SRC/'prompts.json')
    sources=read(SRC/'sources.json')
    assert len(sources)==E
    fk=FK(SRC/'kinematics.npz')
    count=N
    # Do not train on the failed prefix. The observation at cut predicts the
    # first teacher action. State n is a terminal observation, not an RGB index.
    for r in extra:
        d=Path(r['folder'])
        a,b=r['cut'],r['n']
        dry=rehearsal is not None and len(sources)>=E+3
        raw=location(r['key'])/'candidate'/(r['key']+'.npz') if dry else d/'execution.npz'
        with np.load(raw) as z:
            q=z['q']
            if not dry:
                assert np.array_equal(q,np.load(d/'q.npy')) and z['robot'].shape[0]==b+1
                assert z['extrinsic'].shape==(b,3,3,4) and z['intrinsic'].shape==(3,3,3)
                assert np.isfinite(z['extrinsic']).all() and np.isfinite(z['intrinsic']).all()
            assert hashlib.sha256(z['act'][a:b].tobytes()).hexdigest()==r['suffix']
            state,goal=aligned(r,z,fk,encode,source)
        assert np.isfinite(state).all() and np.isfinite(goal).all()
        if (d/'xlabels.npz').exists():
            # This legacy diagnostic was created from the registered targets.
            ee=encode(fk.ee(q[a:b+1]))
            with np.load(d/'xlabels.npz') as z:
                assert np.array_equal(ee[:-1],z['proprio20']) and np.array_equal(ee[1:],z['action20'])
        if r['text'] not in prompts:prompts.append(r['text'])
        table=np.empty((b-a,4),dtype='i4')
        table[:,0],table[:,1]=len(sources),np.arange(a,b)
        table[:,2],table[:,3]=prompts.index(r['text']),np.arange(count,count+b-a)
        sources.append([r['source'],str(d)])
        tables.append(table);states.append(state);actions.append(goal)
        count+=b-a
    assert count==N+new and len(sources)==pop['episodes']
    lookup=np.concatenate(tables)
    save(dest/'sources.json',sources); save(dest/'prompts.json',prompts)
    for key,value in [('lookup',lookup),('actions',np.concatenate(actions)),('proprio',np.concatenate(states))]:
        np.save(dest/(key+'.npy'),value,allow_pickle=False)
    # Couple the new stream to the exact X186 draw stream. For each existing
    # recovery sample only, choose old/new with probability proportional to the
    # number of valid recovery starts. Conditional on new, use the same 185
    # length weighting and 25% takeover preference. Preserve all other draws.
    ids=old('draws').copy()
    ep=lookup[:,0]
    task=np.asarray([0]*108+[r['t']for r in rows])[ep]
    recover=np.asarray([False]*50+[True]*58+[r['style']=='recovery' for r in rows])[ep]
    recover[:33540]=False
    recover[13460:20068]=True
    assert recover[ids].sum()==src['by_category'][4] and not ((ids>=20068)&(ids<20080)).any()
    widths=np.bincount(ep[L:],minlength=len(sources))[E:]
    assert np.array_equal(widths,[len(r['starts'])for r in extra])
    offset=L+np.cumsum(widths)-widths
    for k in range(5):
        old_n=np.count_nonzero((task[:L]==k)&recover[:L])
        choices=np.flatnonzero([r['t']==k for r in extra])
        if not len(choices):continue
        size=widths[choices]
        hits=np.flatnonzero((task[ids]==k)&recover[ids]&(ids<L))
        rng=np.random.default_rng([186,k,617684])
        ix=hits[rng.random(len(hits))<size.sum()/(old_n+size.sum())]
        which=rng.choice(choices,len(ix),p=size/size.sum())
        loc=np.where(rng.random(len(ix))<.25,0,rng.integers(widths[which]))
        ids[ix]=offset[which]+loc
    added=ids>=L
    prev=old('draws')
    assert np.array_equal(task[ids],task[prev]) and np.array_equal(recover[ids],recover[prev])
    assert np.array_equal(ids[~added],prev[~added]) and recover[ids[added]].all()
    assert len(np.unique(ep[ids[added]]))==len(extra)
    np.save(dest/'draws.npy',ids,allow_pickle=False)
    active=np.unique(ids)
    prior=np.unique(prev)
    shared=len(np.intersect1d(active,prior,assume_unique=True))
    bytask=np.bincount(task[ids[added]],minlength=5)
    lengths=np.load(joint/'lengths.npy')
    assert np.array_equal(lookup[L:,3],np.arange(N,N+new))
    assert np.all(lengths[ids[added]]>0)
    # Keep original evaluation cases, explicitly removing any newly trained scene
    # from the independent subset.
    panel=read(M/'native186/native48.json')['tasks']
    touch={(r['t'],r['seed'])for r in extra}
    audit=[]
    for k,group in enumerate(panel):
        data=group['cases']
        before=[s for s,_,_,mark,added185,_ in data if mark=='new' and not added185]
        after=[s for s in before if (k,s)not in touch]
        audit.append(dict(task=k,before=before,after=after,changed=[s for s in before if s not in after]))
    assert sum(len(r['before'])for r in audit)==162
    save(home/'holdout.json',audit)
    recs=[dict(key=r['key'],t=r['t'],seed=r['seed'],branch=r['branch'],cut=r['cut'],n=r['n'],
             start=offset[i].item(),starts=int(widths[i]),physical=N+int(offset[i]-L),
             coop=list(collaboration(r)),draws=int((ep[ids[added]]==E+i).sum()))for i,r in enumerate(extra)]
    save(home/'admitted.json',recs)
    meta=dict(src,version=186,variant='poolplus186',episodes=len(sources),starts=count,windows=len(ids),
              new_action_source=source,actions_sha256=sha(dest/'actions.npy'),proprio_sha256=sha(dest/'proprio.npy'),
              added_episodes=len(extra),added_starts=new,added_draws=int(added.sum()),added_by_task=bytask.tolist(),
              parent_draws=src['draws'],draws=sha(dest/'draws.npy'),manifest=sha(joint/'dense158/manifest159.json'),
              extra_sha256=fingerprint,active=len(active),reusable=shared,build=len(active)-shared,
              mean_valid=float(lengths[ids].mean()),prefix_gib=round(len(active)*409600/2**30,3),
              independent=sum(len(v['after'])for v in audit),seconds=round(time.monotonic()-t,2))
    if name!='seed':
        assert meta['episodes']==2923 and meta['starts']==640086 and new==22402
        branch,=[v for v in recs if v['key']==KEY]
        assert branch['draws']>0 and not any(v['key']==OLD_KEY for v in recs)
        meta['replacement']=dict(branch,control=CONTROL,old_key=OLD_KEY,old_control=BEFORE)
        if rehearsal is None:
            save(home/'effective.json',dict(items=extra,starts=new,episodes=len(extra)))
            meta['effective_sha256']=sha(home/'effective.json')
    save(dest/'prepared.json',meta)
    print('X186 plus',json.dumps(meta),flush=True)


if __name__=='__main__':
    merge(sys.argv[1])
