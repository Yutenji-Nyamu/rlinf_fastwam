"""CPU-only fork acceptance on actual old+new X186 inputs and real teacher labels."""
import os
from pathlib import Path


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    from poolplus186 import SRC,E,L,N,read,save,sha,dirs
    import numpy as np
    import torch
    from xdata import D,H,BATCH,STEPS,WEIGHTS,Frames,Windows,GUIDE_SEED,guide_mask
    import semguide186,train185,loader185
    import joint186
    from prefix186 import _plan,_attach
    from models.processing_xvla import XVLAProcessor
    home,labels=dirs(os.getenv('X186_POOLSET','full'))
    assert home==H and D==home/'x186' and train185.RUN==D/'run'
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
    checked=added=0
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
            assert count(m)[c==2].all()
            checked+=len(ids)
            added+=int((ids>=L).sum())
    for row in recs:
        k=row['start']
        n=row['starts']
        ix=np.array([k,k+n//2,k+n-1])
        rgb,lang=frame[k]
        assert rgb.shape==(3,224,224,3) and lang>=0
        start,spans,y,visible=joint186.labels_cpu(cells,ix)
        assert start.tolist()==[row['cut'],row['cut']+n//2,row['n']-1]
        assert np.all(spans==row['coop'])
        assert y.shape==(3,5,3,16,2048) and np.isfinite(y).all() and visible[:,0].all()
        assert (np.abs(y[:,0]).sum((1,2,3),dtype='f4')>0).all()
        assert not visible[2,1:].any() and row['draws']>0
        assert np.array_equal(w.starts[ix],row['physical']+ix-k)
    loader185.adapted(train185,loader185.Lookahead(None,0),False)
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
         locked_bytes=sum(n for _,n in cells.held186),passed=True)
    save(D/'check_poolplus.json',info)
    print(info,flush=True)


if __name__=='__main__':
    main()
