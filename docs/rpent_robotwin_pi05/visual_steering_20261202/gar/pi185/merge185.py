"""Read-only parent, standalone new pool. Never switch online training or eval aliases."""
from pathlib import Path
from collections import Counter
import os, sys, hashlib, tempfile, time
import numpy as np
from schedule import pool, revised, W
sys.path.append(str(pool.G.parents[2]/'rlinf/docs/rpent_robotwin_pi05/visual_steering_20261202/gar'))

SRC=W/'joint'
D=W/'recovery185'
BASE=SRC/'dense158/manifest159.json'
ADMIT=D/'pi185-candidate.json'
OUT=W/'joint185'
PR=W/'pi185/recovery-preview.json'
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()

def prepare(work,accepted):
    original=pool.read(BASE)
    pop=pool.read(SRC/'population.json')
    assert pop['episodes']==2713 and pop['starts']==599695
    approved=pool.read(D/'frozen.json')['items']
    if accepted:
        rec=pool.read(ADMIT)
        assert rec['original_sha256']==digest(BASE)
        extra=rec['items']
        assert [(r['key'],r['control'])for r in extra]==[(r['key'],r['control'])for r in approved]
        assert all(r['source']=='replayed'and r['stable'] and r['success'] and r['drift']<1e-5 for r in extra)
    else:
        extra=[dict(r,starts=list(range(r['cut'],r['n'])))for r in approved]
    rows=original+extra
    assert len({r['key']for r in rows})==len(rows)
    count=sum(len(r['starts'])for r in extra)
    for r in extra:
        assert r['style']=='recovery' and r['starts']==list(range(r['cut'],r['stop']))
        pop[pool.tasks[r['t']]]['recovery']+=1
    pop['episodes']+=len(extra)
    pop['starts']+=count
    pop['expanded']+=count
    pool.write(work/'population.json',pop)
    pool.event_catalog(work,rows)
    # Rebuild indices without changing a single old semantic target.
    for f in ('catalog.npy','lengths.npy'):
        src=np.load(SRC/f,mmap_mode='r')
        new=np.load(work/f,mmap_mode='r')
        assert np.array_equal(src,new[:len(src)]) and len(new)==len(src)+count
    out,task,style,chosen,flags=revised()(work,rows,64,'joint',preview=True)
    active=chosen>=len(original)
    assert active.any() and (style[active]==4).all()
    assert not ((out>=20068)&(out<20080)).any()
    prev=np.load(W/'pi185/draws64.npy',mmap_mode='r')
    branch=int((flags>=2).sum())
    assert len(prev)==len(out)==8000000 and (np.bincount(task)==1600000).all()
    audit=dict(episodes=pop['episodes'],physical_starts=pop['starts']-12,added=count,by_task=np.bincount(
        task[active],minlength=5).tolist(),unique_episodes=len(np.unique(chosen[active])),
        new_samples=int(active.sum()),all_recovery=int((style==4).sum()),follow=int((style==5).sum()),
        actual_branch=branch,distinct=int(len(np.unique(out))),
        sequence=hashlib.sha256(out.tobytes()).hexdigest())
    if not accepted:
        pool.write(PR,audit)
    else:
        assert audit==pool.read(PR)
        dense=work/'dense158'
        dense.mkdir()
        pool.write(dense/'manifest159.json',rows)
        for name in ('bank148','bank148.json','speed152.json'):
            (work/name).symlink_to((SRC/name).resolve(strict=True))
        revised()(work,rows,64,'joint')
        plan=pool.read(work/'draws64.json')
        assert plan['source_sha256']==audit['sequence']
        pool.write(work/'audit185.json',dict(audit,max_GiB=plan['max_gib'],draw_sha256=plan['draw_sha256'],
            original=digest(BASE),admitted=digest(ADMIT),new_manifest=digest(dense/'manifest159.json')))
    print(audit,flush=True)

def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    if '--wait' in sys.argv:
        deadline=time.monotonic()+10800
        while not ADMIT.exists():
            if time.monotonic()>deadline:raise TimeoutError('awaiting candidate reader checks')
            time.sleep(30)
        assert not OUT.exists()
        with tempfile.TemporaryDirectory(dir=W,prefix='assemble185-')as base:
            stage=Path(base)/'pool'
            stage.mkdir()
            prepare(stage,True)
            stage.rename(OUT)
    else:
        with tempfile.TemporaryDirectory(dir=W,prefix='preview185-') as base:
            prepare(Path(base),False)
if __name__=='__main__':main()
