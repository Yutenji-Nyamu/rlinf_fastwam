"""Read the new deck in the deployed X186 50k loader, CPU-only. No training or updates."""
from cohort187 import *
import numpy as np,time
sys.path[:0]=[str(M/'xlong186'),str(M/'xplus186'),str(M/'pi185'),str(M/'five182'),str(M)]
import poolplus186 as base
from poolplus_check import forced_groups
E,L,N=2923,846895,640086
def run(dry=False):
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    h=H/'pool187'/('test'if dry else 'full')
    z=h/'x186'
    labels=Path.home()/'gar183/pool187/full'
    base.dirs=lambda _: (h,labels)
    import xdata as xd,semguide186
    assert xd.D==z and xd.STEPS==50000 and semguide186.RATE==.5
    meta=read(z/'prepared50.json')
    assert meta['rehearsal']==dry and meta['draws']==base.sha(z/'draws50.npy')
    records=read(h/'admitted.json');w=xd.Windows()
    assert len(records)==58 and len(w.action)==meta['starts']
    old=H/'poolplus186/full'
    for f,current,n in [('actions',w.action,N),('proprio',w.state,L)]:
        assert np.array_equal(current[:n],np.load(old/'x186'/(f+'.npy'),mmap_mode='r'))
    total=forced=added=0;by_rank=[]
    steps=list(range(16))+[249,499,1000,2499,29999,30000,49999]
    for rank in (0,1):
        local=[]
        for i in steps:
            ids,s,a,m,v=w.batch(i,rank)
            assert ids.shape==(128,) and np.array_equal(ids,w.draws[i,rank::2])
            assert np.isfinite(s).all() and np.isfinite(a).all() and not m[~v].any()
            assert np.array_equal(m,w.batch(i,rank)[3])
            c=w.catalog[ids]
            forced+=forced_groups(c,m,v)
            total+=len(ids);added+=int((ids>=L).sum())
            local.append(int((ids>=L).sum()))
        by_rank.append(local)
    touch=w.draws[w.draws>=L]
    assert len(touch)==meta['added_draws']
    episode=np.load(z/'lookup.npy',mmap_mode='r')[touch,0]
    assert np.array_equal(np.unique(episode),np.arange(E,E+58))
    hold=read(h/'holdout.json')
    assert not any((r['t'],r['seed']) in {(g['task'],s)for g in hold for s in g['after']} for r in records)
    status=dict(dry=dry,starts=meta['starts'],episodes=meta['episodes'],sampled_windows=total,
                added_sampled=added,mandatory=forced,steps=steps,rank_additions=by_rank,
                added_draws=len(touch),added_episodes=58,semantic=digest(w.semantic186),draws=meta['draws'],
                holdout=meta['independent'],per_task=np.bincount([records[i-E]['t'] for i in episode],minlength=5).tolist())
    if not dry:
        import joint186
        from poolplus_reader import Reader
        frame=xd.Frames()
        cells=Reader(h,labels,partial=False,warm=False)
        for r in records:
            k=r['start'];n=r['starts']
            a=read(D/'issued'/(r['key']+'.json'))
            assert a['encoded']==digest(w.action[r['physical']:r['physical']+n]) and a['observed']==digest(w.state[k:k+n])
            ids=np.array([k,k+n//2,k+n-1])
            for ix in ids:
                rgb,lang=frame[ix]
                assert rgb.shape==(3,224,224,3) and lang>=0
            start,spans,y,visible=joint186.labels_cpu(cells,ids)
            assert start.tolist()==[r['cut'],r['cut']+n//2,r['n']-1] and np.all(spans==r['coop'])
            assert y.shape==(3,5,3,16,2048) and np.isfinite(y).all() and visible[:,0].all()
            assert (np.abs(y[:,0]).sum((1,2,3),dtype='f4')>0).all() and not visible[2,1:].any()
            assert np.array_equal(w.starts[ids],r['physical']+ids-k)
        status.update(teacher_checked=3*len(records),rgb_checked=3*len(records))
    save(h/'check187.json',status)
    print(status,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='wait':
        while not(H/'pool187/full/pi185/labels185.json').exists():
            if (D/'hold').exists():raise SystemExit('hold')
            time.sleep(5)
    run(sys.argv[1]=='dry')
