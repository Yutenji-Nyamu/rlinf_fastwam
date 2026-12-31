"""Append 4.8M same-pool windows with a separate RNG stream. Never write the 125k data or draw deck."""
from draw187 import *
E=T/'continuation200'
U=E/'joint185'
def build():
    from schedule import revised
    from pathlib import Path
    orig=read(J/'draws64.json')
    x=read(T/'draw-check.json')
    assert orig['steps']==125000 and orig['draw_sha256']==x['draw_sha']
    assert sha(J/'dense158/manifest159.json')==x['manifest']
    source=np.load(J/'draws64.npy',mmap_mode='r')
    assert len(source)==8000000 and hashlib.sha256(source.tobytes()).hexdigest()==x['draw_sha']
    E.mkdir(exist_ok=True)
    for folder in [E/'suffix',U]:
        folder.mkdir(exist_ok=True)
        for name in ('dense158','catalog.npy','lengths.npy','population.json','bank148','bank148.json','speed152.json'):
            target=folder/name
            if not target.is_symlink():target.symlink_to((J/name).resolve(strict=True))
            assert target.resolve(strict=True)==(J/name).resolve(strict=True)
    f=E/'suffix'
    if not (f/'draws64.json').exists():
        import inspect,linecache
        import schedule
        text=inspect.getsource(revised)
        for a,b in [('nsteps=125000','nsteps=75000'),('(30,2)','(18,1)'),('scope=dict(vars(pool))',"src=src.replace('default_rng(182)','default_rng(187002)');assert 'default_rng(187002)' in src\n    scope=dict(vars(pool))")]:
            assert text.count(a)==1
            text=text.replace(a,b)
        d=dict(vars(schedule))
        exec(compile(text,'continuation','exec'),d)
        d['revised']()(f,read(J/'dense158/manifest159.json'),64,'joint')
    later=read(f/'draws64.json')
    assert [sum(r['by_role'].values())for r in later['tasks']]==[960000]*5
    assert len(later['edges'])==19 and later['edges'][6]==25000 and later['edges'][-1]==75000
    seq=np.load(f/'draws64.npy',mmap_mode='r')
    assert len(seq)==4800000 and hashlib.sha256(seq.tobytes()).hexdigest()==later['draw_sha256']
    entire=np.concatenate([source,seq])
    assert len(entire)==12800000 and not ((seq>=20068)&(seq<20080)).any()
    lookup=np.load(W/'x186/lookup.npy',mmap_mode='r')
    assert (lookup[seq,3]>=0).all()
    edges=orig['edges']+[125000+i for i in later['edges'][1:]]
    maps=orig['maps']+later['maps']
    assert edges[24]==100000 and edges[30]==125000 and edges[36]==150000 and edges[48]==200000
    for i,(lo,hi) in enumerate(zip(edges,edges[1:])):
        p=(J if i<30 else f)/'active'/f'64-{i if i<30 else i-30}'
        q=U/'active'/f'64-{i}'
        q.mkdir(exist_ok=True,parents=True)
        meta=read(p/'map.json')
        assert (lo,hi)==tuple(z+125000*(i>=30)for z in [meta['lo'],meta['hi']])
        assert hi%500==0 and meta['sha']==sha(p/'slots.npy')
        for n in ('slots.npy','order.npy'):
            if not (q/n).is_symlink():(q/n).symlink_to((p/n).resolve(strict=True))
            assert (q/n).resolve(strict=True)==(p/n).resolve(strict=True)
        ids=np.load(q/'slots.npy',mmap_mode='r')[entire[lo*64:hi*64]]
        assert ids.min()>=0 and ids.max()<meta['slots']
        write(q/'map.json',dict(meta,part=i,lo=lo,hi=hi))
    combined=hashlib.sha256(entire.tobytes()).hexdigest()
    np.save(U/'draws64.npy',entire)
    rows=orig['tasks']
    for r,add in zip(rows,later['tasks']):
        for k,v in add['by_role'].items():r['by_role'][k]+=v
    stats=dict(steps=200000,source='joint',batch=64,edges=edges,maps=maps,max_gib=max(r[1]for r in maps),draw_sha256=combined,
               draws=12800000,tasks=rows,cache_slots=sum(r[0]for r in maps),distinct=int(len(np.unique(entire))))
    assert stats['max_gib']+96<1500 and [sum(r['by_role'].values()) for r in rows]==[2560000]*5
    write(U/'draws64.json',stats)
    result=dict(steps=200000,batch=64,draw_sha=combined,manifest=x['manifest'],prefix_sha=x['draw_sha'],extra_sha=later['draw_sha256'],
                extra=[960000]*5,follow=sum(r['by_role']['follow']for r in later['tasks']),max_gib=stats['max_gib'],parts=48,
                prefix_unchanged=bool(np.array_equal(np.load(U/'draws64.npy',mmap_mode='r')[:8000000],source)),breaks=[100000,150000])
    write(E/'draw-check.json',result)
    print(result)
if __name__=='__main__':build()
