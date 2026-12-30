"""Read the real pi187 batches, including starts of every new correction, and audit labels."""
from deck187 import *
def verify():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    sys.path.insert(0,str(D))
    import train142 as tr
    import torch
    from style_data152 import Sources,table,metadata
    import guide182,pi_labels187,masks187
    from production185 import job
    job=job.parent/'gar187-five'
    path,cfg=tr.prepare('run')
    assert path==job and not job.exists() and cfg.runner.resume_dir is None
    assert cfg.actor.gar_parent==cfg.actor.size_original_model and cfg.actor.global_batch_size==64
    assert cfg.runner.max_steps==read(J/'draws64.json')['edges'][1]
    assert all(sha(D/k)==v for k,v in read(D/'production.json')['code'].items())
    rows=read(J/'dense158/manifest159.json')
    samples=metadata(cfg)
    cells=pi_labels187.open_reader(None,0)
    cur,events=masks187.timing()
    assert np.array_equal(cells.bridge.current,cur)
    assert len(cells.parts)==784 and len(cells.slot)==651034 and cells.slot.min()>=0
    assert sha(D/'events187.npy')
    assert all(Path(r['folder']).resolve().stat().st_dev in (Path('/home').stat().st_dev,Path('/data').stat().st_dev) for r in rows)
    assert all(f.resolve().stat().st_dev==Path.home().stat().st_dev for f in L.glob('keys-*.safetensors'))
    source=Sources(rows,table(rows),None)
    starts=np.load(W/'x186/lookup.npy',mmap_mode='r')
    hits=np.flatnonzero(np.diff(starts[:,0],prepend=-1)!=0)
    added=hits[starts[hits,0]>=2799]
    assert len(added)==182
    for k in added:
        r=rows[starts[k,0]-108]
        state=source[k-20080]
        with np.load(Path(r['folder'])/'execution.npz') as pkt:
            idx=r['cut']
            wanted=pkt['act'][np.minimum(np.arange(160)+idx,r['stop']-1)]
            assert np.array_equal(state['action'].numpy(),wanted.astype('f4'))
            assert np.array_equal(state['observation.state'].numpy(),pkt['q'][idx].astype('f4'))
        assert starts[k,1]==idx
    for begin in range(0,len(added),16):
        ks=added[begin:begin+16]
        y=cells(ks)
        assert y['visible'][:,0].all() and torch.isfinite(y['features']).all()
        assert np.array_equal(y['start'].numpy(),starts[ks,1])
    count=forced=base=now=0
    dist=np.zeros(21,'i8')
    for i in np.linspace(0,124999,128,dtype=int):
        for rank in [0,1]:
            ids=samples.draws[i*64:i*64+64][rank::2]
            for j in (0,1):
                k=ids[j*16:j*16+16]
                c=samples.catalog[0][k]
                valid=np.arange(160)[None,:]<samples.catalog[1][k,None]
                old=guide182.choose(np.random.default_rng([182,cfg.actor.seed,rank,i*2+j]),c,valid)
                mask=guide182.targets(samples.catalog,k,cfg.actor.seed,rank,i*2+j)
                chosen=mask[:,:,[0,7,6,13]]
                assert mask.shape==(16,160,14) and not mask[~valid].any()
                assert np.array_equal(mask,chosen[:,:,[0]*6+[2]+[1]*6+[3]])
                assert chosen[c==2].all()
                assert np.array_equal(old.sum((1,2)),chosen.sum((1,2)))
                count+=len(k);forced+=int((c==2).sum())
                dist+=np.bincount(chosen.sum((1,2)),minlength=21)
                priority=events[np.where(valid,cur[k,None]+np.arange(160),0)]>0
                base+=int((old&priority).sum());now+=int((chosen&priority).sum())
    assert now>base
    report=dict(count=count,required=forced,old_hits=base,semantic_hits=now,distribution=dist.tolist(),
                checked_issued=len(added),teacher=len(cells.slot),shards=len(cells.parts),cold_start=True,
                recipe=sha(D/'production.json'),source='original',joint_groups=[6,1,6,1],version=187)
    print(report,flush=True);write(T/'verified.json',report)
if __name__=='__main__':verify()
