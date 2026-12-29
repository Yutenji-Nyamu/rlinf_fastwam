"""Offline rehearsal with CPU replay joints. Never opens the formal training deck for writes.

The result predicts draw counts, guide masks and context reuse. It cannot admit a
trajectory, produce a camera label or mark a run ready.
"""
import tempfile
from poolplus186 import *
import poolplus186 as p
import xdata,semguide186,prefix186
from poolplus_check import forced_groups
from poolplus_variant import replace,location,folder,reference,KEY,OLD_KEY


def compare(w,items,rows):
    """Reconstruct both histories without changing the sampler, loader or any training file."""
    import copy
    from io import BytesIO
    from xmodel import encode
    from recoverwide_action import aligned
    fk=xdata.FK(SRC/'kinematics.npz')
    log={}
    for source in ['registered','issued']:
        test=copy.copy(w)
        test.action=w.action.copy()
        for i,(r,row) in enumerate(zip(items,rows)):
            assert r['key']==row['key']
            raw=folder(r)/'execution.npz' if i<3 else location(r['key'])/'candidate'/(r['key']+'.npz')
            with np.load(raw) as z:
                state,goal=aligned(r,z,fk,encode,source)
            a,k,c=row['start'],row['physical'],row['starts']
            assert np.array_equal(state,w.state[a:a+c])
            test.action[k:k+c]=goal
        assert np.array_equal(test.action[:N],w.action[:N])
        buf=BytesIO()
        np.save(buf,test.action,allow_pickle=False)
        features=semguide186.table(test)
        log[source]=dict(actions_sha256=hashlib.sha256(buf.getbuffer()).hexdigest(),
                         semantic_sha256=hashlib.sha256(features).hexdigest(),
                         matches_rehearsal=bool(np.array_equal(w.action,test.action)))
        if source=='registered':
            ref,prev=test.action,features
    assert np.array_equal(features[:N],prev[:N]) and log['issued']['matches_rehearsal']
    delta=abs(test.action[N:]-ref[N:])
    terminal=np.zeros(len(delta),dtype=bool)
    terminal[[a['physical']-N+a['starts']-1 for a in rows]]=True
    pick=w.draws[w.draws>=L]
    lo=w.starts[pick]-N
    hi=lo+w.length[pick]
    assert hi.max()==len(delta)
    def stats(diff):
        integral=np.r_[0,np.cumsum(diff)]
        count=integral[hi]-integral[lo]
        return dict(rows=int(diff.sum()),last=int(diff[terminal].sum()),
                    windows=int((count>0).sum()),tokens=int(count.sum()))
    log.update(offline=True,source='smooth_124',sampled_windows=int(len(pick)),
         supervised_steps=int(np.sum(hi-lo)),steps=len(delta),all_differences=stats(delta.any(1)),
         any_coordinate_over_0_00001=stats((delta>1e-5).any(1)),
         changed_semantic_flags=stats((features[N:]!=prev[N:]).any(1)),
         changed_jaw_threshold=stats(((test.action[N:,[9,19]]>.7)!=(ref[N:,[9,19]]>.7)).any(1)))
    print('offline comparison',log,flush=True)
    save(BASE/'poolplus_label_compare.json',log)


def rehearsal():
    plan=read(DATA/'frozen.json')
    items=replace(plan['items'],camera=False)
    assert len(items)==plan['episodes'] and plan['starts']+176==sum(len(r['starts']) for r in items)
    assert all(r['success'] and r['stable'] and r['starts']==list(range(r['cut'],r['n']))for r in items)
    for r in items:
        r['folder']=str(folder(r))
    with tempfile.TemporaryDirectory(dir=BASE,prefix='rehearsal-') as tmp:
        root=Path(tmp)
        p.merge('rehearsal',rehearsal=(root,items))
        dest=root/'x186'
        rows=read(root/'admitted.json')
        report=read(dest/'prepared.json')
        assert len(rows)==len(items)
        assert sum(r['draws'] for r in rows)==report['added_draws']
        assert report['independent']==sum(len(t['after']) for t in read(root/'holdout.json'))
        xdata.POOL=root/'joint185'
        xdata.D=dest
        prefix186.D=dest
        prefix186.WEIGHTS=dest/'base'
        # x186 imports its own mask_for on demand. Use the expanded table.
        semguide186.D=dest
        semguide186.POOL=root/'joint185'
        w=xdata.Windows()
        for row in rows:
            k,c,a=row['physical'],row['starts'],row['start']
            ref=reference(row['key'])
            assert ref['key']==row['key']
            assert ref['encoded']==hashlib.sha256(w.action[k:k+c].tobytes()).hexdigest()
            assert ref['observed']==hashlib.sha256(w.state[a:a+c].tobytes()).hexdigest()
        idx=np.flatnonzero((w.draws>=L).any(1))
        n=mandatory=0
        assert report['new_action_source']=='issued'
        assert np.array_equal(w.action[:N],np.load(SRC/'actions.npy',mmap_mode='r'))
        assert np.array_equal(w.state[:L],np.load(SRC/'proprio.npy',mmap_mode='r'))
        # Exercise at least one real training batch containing each recovery.
        all_added=np.flatnonzero(w.draws.reshape(-1)>=L)
        lookup=np.load(dest/'lookup.npy',mmap_mode='r')
        _,occ=np.unique(lookup[w.draws.reshape(-1)[all_added],0],return_index=True)
        assert len(occ)==len(items)
        samples=np.unique(np.r_[idx[:16],idx[-4:],all_added[occ]//256])
        covered=set()
        for i in samples:
            for rank in (0,1):
                ids,s,a,mask,v=w.batch(int(i),rank)
                assert np.isfinite(s).all() and np.isfinite(a).all() and not mask[~v].any()
                ix=ids>=L
                if ix.any():
                    covered.update(lookup[ids[ix],0].tolist())
                    assert np.array_equal(a[ix,0],w.action[w.starts[ids[ix]]])
                    cat=w.catalog[ids]
                    base=xdata.guide_mask(cat,v,rank,int(i))
                    def count(g):
                        return np.stack([g[:,:,:9].any(2),g[:,:,10:19].any(2),g[:,:,9],g[:,:,19]],-1)
                    assert np.array_equal(count(mask).sum((1,2)),count(base).sum((1,2)))
                    mandatory+=forced_groups(cat,mask,v)
                n+=int(np.sum(ids>=L))
        assert len(covered)==len(items)==124 and mandatory>0
        total=(w.draws>=L).sum(1).cumsum()
        active=np.unique(w.draws)
        unseen=np.setdiff1d(active,np.unique(np.load(SRC/'draws.npy')))
        assert (unseen>=L).all() and len(unseen)==report['build']
        import torch
        from models.processing_xvla import XVLAProcessor
        proc=XVLAProcessor.from_pretrained(str(prefix186.WEIGHTS),local_files_only=True)
        old,oldkeys,_=prefix186._attach(proc)
        src,_,need=prefix186._plan(active,oldkeys)
        assert len(src)==report['reusable'] and np.array_equal(active[need],unseen)
        sub=src[::max(1,len(src)//128)]
        assert torch.isfinite(old[sub]).all() and old[sub].count_nonzero()
        new=report['replacement']
        ii=new['start']
        hit=np.flatnonzero((w.draws.ravel()>=ii)&(w.draws.ravel()<ii+new['starts']))
        assert len(hit)==new['draws'] and new['key']==KEY and all(r['key']!=OLD_KEY for r in rows)
        key_data=dict(new,first_update=int(hit[0]//256+1),first_frame=int(new['cut']+w.draws.ravel()[hit[0]]-ii),
          active_keys=len(np.unique(w.draws.ravel()[hit])),encoded_sha256=reference(KEY)['encoded'],
          old_encoded_sha256=reference(OLD_KEY)['encoded'],old_draws=0)
        info=dict(offline_rehearsal=True,ready_for_training=False,replacement=key_data,
                  attached_old_rows=len(old),checked_old_rows=len(sub),covered_episodes=len(covered),
                  checked_issued_pairs=len(rows),checked_forced_groups=mandatory,
                  new_action_source=report['new_action_source'],actions_sha256=report['actions_sha256'],
                  proprio_sha256=report['proprio_sha256'],semantic_sha256=hashlib.sha256(w.semantic186).hexdigest(),
                  checked_windows=len(samples)*256,
                  trajectories=len(rows),starts=report['added_starts'],
                  added_by_task=report['added_by_task'],admitted_independent_if_verified=report['independent'],
                  added_in_probe=int(total[15]),added_through_250=int(total[249]),
                  seen=n,added_draws=int(total[-1]),min_added=min(r['draws'] for r in rows),
                  expected_draws=report['draws'],shared=report['reusable'],build=len(unseen))
        if '--compare' in sys.argv:
            compare(w,items,rows)
        save(BASE/'plus_forecast.json',info)
        print(info,flush=True)


if __name__=='__main__':
    rehearsal()
