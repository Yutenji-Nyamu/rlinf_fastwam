"""Offline rehearsal with CPU replay joints. Never opens the formal training deck for writes.

The result predicts draw counts, guide masks and context reuse. It cannot admit a
trajectory, produce a camera label or mark a run ready.
"""
import inspect
import tempfile
from poolplus186 import *
import poolplus186 as p
import xdata,semguide186


def rehearsal():
    plan=read(DATA/'frozen.json')
    items=plan['items']
    assert len(items)==plan['episodes'] and plan['starts']==sum(len(r['starts']) for r in items)
    assert all(r['success'] and r['stable'] and r['starts']==list(range(r['cut'],r['n']))for r in items)
    for r in items:
        r['folder']=str(DATA/'frames'/r['key'])
    with tempfile.TemporaryDirectory(dir=BASE,prefix='rehearsal-') as tmp:
        root=Path(tmp)
        body=inspect.getsource(p.merge)
        body=body[:body.index('        q=np.load(')]+'''        if len(sources)<E+3:
            q=np.load(d/'q.npy')
        else:
            with np.load(DATA/'candidate'/(r['key']+'.npz')) as z:
                q=z['q']
        a,b=r['cut'],r['n']
        assert q.shape==(b+1,14) and np.isfinite(q).all() and a<b
'''+body[body.index('        ee=encode('):]
        scope=dict(vars(p),dirs=lambda _: (root, None),claims=lambda _: (items,sha(DATA/'frozen.json')))
        exec(compile(body,'<CPU-only rehearsal>','exec'),scope)
        scope['merge']('rehearsal')
        dest=root/'x186'
        rows=read(root/'admitted.json')
        report=read(dest/'prepared.json')
        assert len(rows)==len(items)
        assert sum(r['draws'] for r in rows)==report['added_draws']
        assert report['independent']==sum(len(t['after']) for t in read(root/'holdout.json'))
        xdata.POOL=root/'joint185'
        xdata.D=dest
        # x186 imports its own mask_for on demand. Use the expanded table.
        semguide186.D=dest
        semguide186.POOL=root/'joint185'
        w=xdata.Windows()
        idx=np.flatnonzero((w.draws>=L).any(1))
        n=0
        for i in np.r_[idx[:16],idx[-4:]]:
            for rank in (0,1):
                ids,s,a,mask,v=w.batch(int(i),rank)
                assert np.isfinite(s).all() and np.isfinite(a).all() and not mask[~v].any()
                n+=int(np.sum(ids>=L))
        total=(w.draws>=L).sum(1).cumsum()
        active=np.unique(w.draws)
        unseen=np.setdiff1d(active,np.unique(np.load(SRC/'draws.npy')))
        assert (unseen>=L).all() and len(unseen)==report['build']
        info=dict(offline_rehearsal=True,ready_for_training=False,
                  trajectories=len(rows),starts=report['added_starts'],
                  added_by_task=report['added_by_task'],admitted_independent_if_verified=report['independent'],
                  added_in_probe=int(total[15]),added_through_250=int(total[249]),
                  seen=n,added_draws=int(total[-1]),min_added=min(r['draws'] for r in rows),
                  expected_draws=report['draws'],shared=report['reusable'],build=len(unseen))
        save(BASE/'plus_forecast.json',info)
        print(info,flush=True)


if __name__=='__main__':
    rehearsal()
