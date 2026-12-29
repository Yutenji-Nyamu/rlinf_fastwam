"""CPU-only fork acceptance on actual old+new X186 inputs and real teacher labels."""
import os,hashlib
from pathlib import Path


def forced_groups(catalog,mask,valid):
    """A required arm target keeps all three translation and six rotation coordinates."""
    import numpy as np
    must=(catalog==2)
    complete=np.stack((mask[:,:,:9].all(2),mask[:,:,10:19].all(2),mask[:,:,9],mask[:,:,19]),-1)
    assert not must[~valid].any() and complete[must].all()
    return int(must.sum())


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    from poolplus186 import SRC,E,L,N,DATA,read,save,sha,dirs
    from poolplus_variant import KEY,OLD_KEY,CONTROL,reference
    from poolplus_times import inspect_row
    import numpy as np
    import torch
    from xdata import D,H,BATCH,STEPS,WEIGHTS,Frames,Windows,GUIDE_SEED,guide_mask
    import semguide186,train185,loader185
    import joint186
    from prefix186 import _plan,_attach
    from models.processing_xvla import XVLAProcessor
    home,labels=dirs(os.getenv('X186_POOLSET','full'))
    assert home==H and D==home/'x186' and train185.RUN==D/'run'
    excluded=[]
    if home.name=='full':
        from poolplus_exclusion import apply_approved
        excluded=apply_approved(home)
    meta=read(D/'prepared.json')
    recs=read(home/'admitted.json')
    assert meta['variant']=='poolplus186' and len(recs)==meta['added_episodes']
    assert meta['batch']==BATCH==256 and STEPS==30000 and semguide186.RATE==.5
    assert joint186.weights(499)==(0.,0.) and joint186.weights(999)==(.75,.3)
    assert sha(D/'draws.npy')==meta['draws'] and (SRC/'base').samefile(WEIGHTS)
    frame=Frames()
    w=Windows()
    os.environ.setdefault('X186_EXTERNAL_PIN','1')
    cells=joint186.reader(0)
    assert cells.held186 and sum(n for _,n in cells.held186)>=meta['added_starts']*3*16*2048*2
    assert np.array_equal(cells.bridge.current,w.starts)
    assert len(w.draws)*BATCH==7680000 and np.sum(w.draws>=L)==meta['added_draws']
    checked=added=mandatory=0
    groups=[0,15,249,499,500,749,999,15000,STEPS-1]
    for i in groups:
        for rank in (0,1):
            ids,s,a,m,v=w.batch(i,rank)
            assert len(ids)==128 and np.array_equal(ids,w.draws[i,rank::2])
            assert np.isfinite(s).all() and np.isfinite(a).all() and not m[~v].any()
            assert np.array_equal(m,w.batch(i,rank)[3])
            c=w.catalog[ids]
            baseline=guide_mask(c,v,rank,i)
            def count(g):
                return np.stack([g[:,:,:9].any(2),g[:,:,10:19].any(2),g[:,:,9],g[:,:,19]],-1)
            assert np.array_equal(count(m).sum((1,2)),count(baseline).sum((1,2)))
            mandatory+=forced_groups(c,m,v)
            checked+=len(ids)
            added+=int((ids>=L).sum())
    additions=read(home/'effective.json' if home.name=='full' else DATA/'seed.json')['items']
    assert len(recs)==len(additions)
    target_source=meta.get('new_action_source','registered')
    assert target_source==('issued' if home.name=='full' else 'registered')
    if home.name=='full':
        assert len(recs)==meta['added_episodes']==124 and meta['added_starts']==22402
        assert sha(home/'effective.json')==meta['effective_sha256']
        assert meta['replacement']['control']==CONTROL and meta['replacement']['key']==KEY
        assert all(r['key']!=OLD_KEY for r in recs)
        assert len(set(row['key'] for row in recs))==124
        assert sorted(r['key'] for r in recs if not r['draws'])==excluded
        touched=w.draws[w.draws>=L]
        episodes=np.load(D/'lookup.npy',mmap_mode='r')[touched,0]-E
        assert np.array_equal(np.bincount(episodes,minlength=124),[r['draws'] for r in recs])
        assert meta['actions_sha256']==sha(D/'actions.npy') and meta['proprio_sha256']==sha(D/'proprio.npy')
        assert np.array_equal(w.action[:N],np.load(SRC/'actions.npy',mmap_mode='r'))
        assert np.array_equal(w.state[:L],np.load(SRC/'proprio.npy',mmap_mode='r'))
        assert np.array_equal(w.catalog[:L],np.load(SRC.parent/'joint185/catalog.npy',mmap_mode='r'))
    verified=0
    for row,admitted in zip(recs,additions):
        k=row['start']
        n=row['starts']
        assert admitted['key']==row['key']
        checked_row=inspect_row(admitted,frame,w,k,target_source)
        assert checked_row['steps']==n and checked_row['final']==row['n']-1
        if target_source=='issued':
            ref=reference(row['key'])
            assert ref['key']==row['key']
            assert ref['encoded']==hashlib.sha256(w.action[row['physical']:row['physical']+n].tobytes()).hexdigest()
            assert ref['observed']==hashlib.sha256(w.state[k:k+n].tobytes()).hexdigest()
            verified+=1
        ix=np.array([k,k+n//2,k+n-1])
        rgb,lang=frame[k]
        assert rgb.shape==(3,224,224,3) and lang>=0
        start,spans,y,visible=joint186.labels_cpu(cells,ix)
        assert start.tolist()==[row['cut'],row['cut']+n//2,row['n']-1]
        assert np.all(spans==row['coop'])
        assert y.shape==(3,5,3,16,2048) and np.isfinite(y).all() and visible[:,0].all()
        assert (np.abs(y[:,0]).sum((1,2,3),dtype='f4')>0).all()
        assert not visible[2,1:].any() and (row['draws']>0)==(row['key']not in excluded)
        assert np.array_equal(w.starts[ix],row['physical']+ix-k)
    loader185.adapted(train185,loader185.Lookahead(None,0),False)
    loader185.adapted(train185,loader185.Lookahead(None,0),True)
    keys=np.unique(w.draws)
    proc=XVLAProcessor.from_pretrained(str(WEIGHTS),local_files_only=True)
    try:
        old,oldkeys,token=_attach(proc)
    except (OSError,AssertionError,KeyError,ValueError) as exc:
        print('Cold prefill required',repr(exc),flush=True)
        src,need=[],keys
    else:
        src,dst,need=_plan(keys,oldkeys)
        assert len(src)==meta['reusable'] and len(need)==meta['build'] and (keys[need]>=L).all()
        sub=src[::max(1,len(src)//128)]
        assert torch.isfinite(old[sub]).all() and old[sub].count_nonzero()
    audit=read(home/'holdout.json')
    assert sum(len(r['after']) for r in audit)==meta['independent']
    assert not any((r['t'],r['seed']) in {(g['task'],s)for g in audit for s in g['after']} for r in recs)
    total=np.cumsum((w.draws>=L).sum(1))
    info=dict(draws=meta['draws'],pool=meta['variant'],episodes=meta['episodes'],starts=meta['starts'],
         added=meta['added_episodes'],added_starts=meta['added_starts'],added_draws=int(total[-1]),
         first_step=int(np.flatnonzero(total)[0]+1),added_in_probe=int(total[15]),added_through_250=int(total[249]),
         by_task=meta['added_by_task'],rank_windows=checked,rank_new=added,teacher_keys=len(cells.bridge.frame),
         receipt=read(home/'pi185/labels185.json'),rgb_episodes=len(recs),holdout=meta['independent'],
         checked_labels=len(recs)*3,shared=len(src),build=len(need),
         new_action_source=target_source,checked_rgb=len(recs)*3,checked_actions=meta['added_starts'],
         checked_issued_pairs=verified,checked_forced_groups=mandatory,
         semantic_sha256=hashlib.sha256(w.semantic186).hexdigest(),
         actions_sha256=sha(D/'actions.npy'),proprio_sha256=sha(D/'proprio.npy'),
         locked_bytes=sum(n for _,n in cells.held186),passed=True)
    assert mandatory>0
    if home.name=='full':
        info.update(exclusion=meta.get('exclusion',{}),excluded_keys=excluded,
                    eligible_added_episodes=verified-len(excluded),
                    eligible_added_starts=sum(r['starts']for r in recs if r['draws']))
        assert target_source=='issued' and verified==124 and info['checked_labels']==372
        assert info['episodes']==2923 and info['starts']==info['teacher_keys']==640086
        new,=[row for row in recs if row['key']==KEY]
        n=new['starts']
        i=new['start']
        k=new['physical']
        drawn=w.draws.ravel()
        hits=np.flatnonzero((drawn>=i)&(drawn<i+n))
        assert n==234 and len(hits)==new['draws']>0
        assert np.array_equal(w.action[k:k+n],w.action[w.starts[i:i+n]])
        shard,=[s for s in read(home/'pi185/delta_checksums.json') if s['key']==KEY]
        assert shard['first']==k and shard['stop']==k+n
        info.update(replacement=dict(meta['replacement'],first_update=int(hits[0]//256+1),
           first_frame=int(new['cut']+drawn[hits[0]]-i),active_keys=int(len(np.unique(drawn[hits]))),
           old_draws=0,encoded_sha256=reference(KEY)['encoded'],teacher=shard))
        assert info['added_in_probe']>0 and info['added_draws']>0
    save(D/'check_poolplus.json',info)
    print(info,flush=True)


if __name__=='__main__':
    main()
