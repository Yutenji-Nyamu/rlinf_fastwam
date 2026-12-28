"""Generate an independent 185 five-task stream with the 182 event definitions."""
from pathlib import Path
import sys, inspect, json, time
HERE=Path(__file__).resolve().parent
A=HERE.parent/'five182'
G=HERE.parents[1]
W=G/'handoff182'
sys.path[:0]=[str(A),str(G/'train182-joint-32-12'),str(HERE.parent)]
import pool182 as pool
import numpy as np

def revised():
    src=inspect.getsource(pool.drawing)
    for old,new in [('nsteps=length(mode)','nsteps=125000'),('assert width==32','assert width==64'),
                    ('[16,32,48,64,80,100]','[15,30,45,60,75,100]'),
                    ('focus=rng.random(num)<.50','focus=rng.random(num)<.60'),
                    ('(JOINT_PARTS,JOINT_PASSES)','(30,2)')]:
        assert src.count(old)==1,old
        src=src.replace(old,new)
    scope=dict(vars(pool))
    exec(compile(src,'pool185','exec'),scope)
    return scope['drawing']

def generate():
    x=W/'pi185';x.mkdir(exist_ok=True)
    src=W/'joint'
    for name in ('dense158','population.json','catalog.npy','lengths.npy','bank148.json','bank148','speed152.json'):
        alias=x/name
        if not alias.exists(): alias.symlink_to(src/name)
        assert alias.resolve(strict=True)==(src/name).resolve()
    info=pool.read(x/'dense158/manifest159.json')
    assert pool.read(x/'population.json')['starts']-12==599683 # legacy alignment gap
    if not (x/'draws64.json').is_file():revised()(x,info,64,'joint')
    r=pool.read(x/'draws64.json')
    assert r['draws']==8000000 and r['steps']==125000 and r['batch']==64
    s=np.load(x/'draws64.npy',mmap_mode='r')
    assert not ((s>=20068)&(s<20080)).any()
    a=np.load(x/'catalog.npy',mmap_mode='r')
    hit=(a==2).any(axis=(1,2))
    wh=[sum(t['by_role'].values()) for t in r['tasks']]
    assert wh==[1600000]*5
    report=dict(batch=64,steps=125000,by_task=wh,follow=sum(t['by_role']['follow']for t in r['tasks']),
                branch=int(hit[s].sum()),distinct=r['distinct'],max_gib=r['max_gib'],sha=r['draw_sha256'])
    pool.write(x/'audit.json',report)
    print(report,flush=True)

if __name__=='__main__':generate()
