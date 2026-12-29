"""Only change hits of explicitly named added recoveries.

The CLI writes to a temporary deck and a separate rehearsal report. A separate,
explicitly approved list can be applied by the final CPU check before training.
"""
from poolplus186 import BASE,DATA,E,L,N,SRC,read,save,sha
from pathlib import Path
import hashlib,sys,tempfile,os
import numpy as np


def adjust(home,exclude):
    # Leave physical records and the original, conservative holdout untouched.
    dest=home/'x186'
    assert not (dest/'check_poolplus.json').exists() and not (dest/'run/latest.json').exists()
    assert not list((dest/'run').glob('step-*.pt'))
    report=read(dest/'prepared.json')
    assert report['new_action_source']=='issued' and 'exclusion' not in report
    recs=read(home/'admitted.json')
    assert len(recs)==report['added_episodes']==124 and len({r['key']for r in recs})==124
    exclude=sorted(set(exclude))
    assert set(exclude)<={r['key'] for r in recs}
    ids=np.load(dest/'draws.npy')
    assert sha(dest/'draws.npy')==report['draws']
    pos=np.flatnonzero(ids>=L)
    old=ids[pos].copy()
    lookup=np.load(dest/'lookup.npy',mmap_mode='r')
    cat=np.load(home/'joint185/catalog.npy',mmap_mode='r')
    task=np.array([r['t'] for r in recs])
    skip=np.array([r['key'] in exclude for r in recs])
    size=np.array([r['starts'] for r in recs])
    offset=np.array([r['start'] for r in recs])
    ix=lookup[old,0]-E
    assert np.array_equal(np.bincount(ix,minlength=124),[r['draws'] for r in recs])
    removed=[]
    for i,row in enumerate(recs):
        if skip[i]:
            removed.append(dict(key=row['key'],starts=row['starts'],draws=row['draws']))
    for k in sorted(set(task[skip].tolist())):
        eligible=np.flatnonzero((task==k)&~skip)
        assert len(eligible)>0
        affected=pos[skip[ix]&(task[ix]==k)]
        assert not (cat[np.unique(ids[affected])]==2).any()
        rng=np.random.default_rng([186,617684,124,k])
        choice=rng.choice(eligible,len(affected),p=size[eligible]/size[eligible].sum())
        loc=np.where(rng.random(len(choice))<.25,0,rng.integers(size[choice]))
        ids[affected]=offset[choice]+loc
        assert not (cat[np.unique(ids[affected])]==2).any()
    new=lookup[ids[pos],0]-E
    assert len(pos)==report['added_draws'] and np.array_equal(task[ix],task[new])
    assert not skip[new].any() and np.array_equal(ids[pos]!=old,skip[ix])
    counts=np.bincount(new,minlength=124)
    assert np.array_equal(counts==0,skip)
    for i,row in enumerate(recs):
        row['draws']=int(counts[i])
    exposure={(row['t'],row['seed'])for row in recs if row['draws']}
    projected=[]
    for entry in read(home/'holdout.json'):
        after=[s for s in entry['before'] if (entry['task'],s) not in exposure]
        assert set(entry['after'])<=set(after)
        projected.append(dict(task=entry['task'],after=after,conservative=entry['after'],
                              restored=[s for s in after if s not in entry['after']]))
    keys=np.unique(ids)
    oldkeys=np.unique(np.load(SRC/'draws.npy'))
    shared=len(np.intersect1d(keys,oldkeys,assume_unique=True))
    assert shared==report['reusable']
    path=dest/'draws.npy'
    tmp=dest/'draws-adjusted.npy'
    np.save(tmp,ids,allow_pickle=False)
    record=dict(excluded=removed,changed_slots=int(skip[ix].sum()),base_draws=report['draws'],
                training_trajectories=int((~skip).sum()),eligible_added_starts=int(size[~skip].sum()),
                new_draws=int(len(pos)),after_holdout=sum(len(g['after'])for g in projected),
                conservative_holdout=report['independent'],exposed_total=int(len(np.unique(lookup[ids,0]))),
                by_task=[len(g['after'])for g in projected],prefix_old=shared,prefix_new=len(keys)-shared,
                min_positive=int(counts[~skip].min()))
    lengths=np.load(home/'joint185/lengths.npy',mmap_mode='r')
    report.update(draws=sha(tmp),exclusion=record,active=len(keys),build=len(keys)-shared,
                  mean_valid=float(lengths[ids].mean()),prefix_gib=round(len(keys)*409600/2**30,3))
    tmp.replace(path)
    save(home/'admitted.json',recs)
    save(home/'exposure_holdout.json',projected)
    save(dest/'prepared.json',report)
    return record


def apply_approved(home):
    from poolplus186 import dirs
    from poolplus_variant import KEY,CONTROL
    assert home==dirs('full')[0] and not os.environ.get('CUDA_VISIBLE_DEVICES')
    d=home/'x186'
    path=BASE/'poolplus_selection.json'
    choice=read(path)
    assert choice['approved'] and choice['frozen']==sha(DATA/'frozen.json')
    assert choice['replacement']==KEY and choice['control']==CONTROL
    exclude=choice['keys']
    assert exclude==sorted(set(exclude))
    before=read(d/'prepared.json')
    if not exclude:
        assert before['replacement']['key']==KEY and before['replacement']['draws']>0
        assert before['draws']==choice['expected_draws']==choice['base_draws']==sha(d/'draws.npy')
        return []
    if 'exclusion' not in before:
        assert before['draws']==choice['base_draws']
        assert not (d/'check_poolplus.json').exists()
        # All three are immutable hard links to the original unfiltered files.
        # adjust() writes fresh files via atomic rename, never in place.
        for file in (d/'draws.npy',d/'prepared.json',home/'admitted.json'):
            prev=file.with_name('all124-'+file.name)
            if prev.exists():assert file.samefile(prev)
            else:os.link(file,prev)
        adjust(home,exclude)
    now=read(d/'prepared.json')
    assert now['draws']==choice['expected_draws']==sha(d/'draws.npy')
    assert sorted(row['key']for row in now['exclusion']['excluded'])==exclude
    assert read(path)==choice
    return exclude


def trial(exclude):
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    from poolplus_variant import replace,folder
    from poolplus186 import merge
    from poolplus_check import forced_groups
    import xdata,semguide186,prefix186,torch
    from models.processing_xvla import XVLAProcessor
    items=replace(read(DATA/'frozen.json')['items'],camera=False)
    for row in items:
        row['folder']=str(folder(row))
    with tempfile.TemporaryDirectory(dir=BASE,prefix='rehearsal-') as tmp:
        root=Path(tmp)
        dest=root/'x186'
        merge('rehearsal',rehearsal=(root,items))
        baseline=np.load(dest/'draws.npy')
        audit=adjust(root,exclude)
        digest=read(dest/'prepared.json')
        xdata.POOL=semguide186.POOL=root/'joint185'
        xdata.D=semguide186.D=prefix186.D=dest
        prefix186.WEIGHTS=dest/'base'
        w=xdata.Windows()
        recs=read(root/'admitted.json')
        lookup=np.load(dest/'lookup.npy')
        ids=w.draws.ravel()
        diff=np.flatnonzero(ids!=baseline)
        assert len(diff)==audit['changed_slots'] and (ids[diff]>=L).all() and (baseline[diff]>=L).all()
        old_assignment=np.unique(lookup[baseline[diff],0])
        assert sorted(recs[i-E]['key']for i in old_assignment)==sorted(set(exclude))
        assert not np.isin(lookup[ids,0],old_assignment).any()
        seen=np.flatnonzero(ids>=L)
        _,hit=np.unique(lookup[ids[seen],0],return_index=True)
        samples=np.unique(np.r_[seen[hit]//256,np.arange(16),diff[::max(1,len(diff)//12)]//256])
        touched=set()
        must=0
        for i in samples:
            for rank in (0,1):
                keys,_,a,m,v=w.batch(int(i),rank)
                assert np.array_equal(a[:,0],w.action[w.starts[keys]])
                assert not m[~v].any()
                must+=forced_groups(w.catalog[keys],m,v)
                touched.update(lookup[keys[keys>=L],0].tolist())
        assert len(touched)==audit['training_trajectories'] and must>0
        proc=XVLAProcessor.from_pretrained(str(prefix186.WEIGHTS),local_files_only=True)
        old,oldkeys,_=prefix186._attach(proc)
        active=np.unique(ids)
        src,_,need=prefix186._plan(active,oldkeys)
        assert len(src)==audit['prefix_old'] and len(need)==audit['prefix_new'] and (active[need]>=L).all()
        sub=src[::max(1,len(src)//128)]
        assert torch.isfinite(old[sub]).all() and old[sub].count_nonzero()
        summary=dict(audit,offline_only=True,draws_sha256=sha(dest/'draws.npy'),
                     same_actions=sha(dest/'actions.npy')==digest['actions_sha256'],
                     same_state=sha(dest/'proprio.npy')==digest['proprio_sha256'],
                     semantic_sha256=hashlib.sha256(w.semantic186).hexdigest(),
                     forced_groups=must,checked_windows=len(samples)*256,total_windows=len(ids),
                     prefix_gib=digest['prefix_gib'],total_added_draws_by_task=digest['added_by_task'])
        assert summary['same_actions'] and summary['same_state']
        save(BASE/'poolplus_exclusion_trial.json',summary)
        print('offline test',summary,flush=True)


if __name__=='__main__':
    trial(sys.argv[1:])
