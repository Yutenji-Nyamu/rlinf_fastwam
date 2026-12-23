"""Exercise only the frozen data indexing and point masks. No model, optimizer, or queue changes."""
from pathlib import Path
from collections import Counter
import sys,subprocess
from switch155 import M,G,write
stage=G/'preview155'

def draw():
    sys.path.insert(0,str(stage))
    import train142 as tr, style_data152 as ds, numpy as np
    from gar_worker117 import targets
    _,cfg=tr.prepare('run')
    b=ds.metadata(cfg)
    empty={};samples=set();rescued=Counter();stages={};seen=Counter();allrows=Counter();points=Counter();steps=100000; allseen=Counter()
    for step in range(steps):
        for rank in range(2):
            ids=np.array([b.index(step*32+i) for i in range(rank,32,2)])
            masks=targets(b.priority,ids,cfg.actor.seed,rank,step)
            for i,x in enumerate(ids):
                f=int(x)
                if f<ds.NEW:
                    allrows['normal' if f<ds.RAW or f>=ds.BASE else 'recovery']+=1
                    continue
                j,k,drop=b.pairs[f-ds.NEW]
                r=b.info[j]
                allrows[r['style']]+=1
                if r['style']!='follow':
                    if r['style']!='recovery':allseen[(r['style'],j,k)]+=1
                    continue
                active=masks[i].astype(bool)
                changed=b.priority[f]<=1
                n=int(active.sum());assert int(changed.sum())==6
                h=stages.setdefault(r['stage'],Counter())
                h['draws']+=1
                h['has_target']+=int(active[changed].all())
                h['zero']+=int(n==0)
                sample=(str(r['key']),int(r['branch']))
                samples.add(sample)
                if n==0:
                    empty.setdefault(sample[0],set()).add(sample[1])
                    # Test the minimal alternative on this row only, without redrawing any sample.
                    active |= changed
                    assert int(active.sum())==6
                    rescued[r['stage']]+=1
                assert active[changed].all()
                seen[f]+=1
                points[n]+=1
        if (step+1)%5000==0:print(step+1,allrows,flush=True)
    assert sum(allrows.values())==32*steps and len(b.follow)==186
    out=dict(draws=32*steps,count=allrows,unique=len(seen),min_seen=min(seen.values()),max_seen=max(seen.values()),stages=stages,known_dimensions=points)
    out.update(empty_pairs=len(empty),both_branches_hidden=sum(len(t)==2 for t in empty.values()),
               branches=len(samples),restored_targets=rescued,has_target_after=sum(seen.values()))
    out['repeats']={}
    for key in ('fast','careful','lift_high','follow'):
        counts=list(seen.values()) if key=='follow' else [n for (s,j,k),n in allseen.items() if s==key]
        out['repeats'][key]=[len(counts),min(counts),float(np.median(counts)),max(counts)]
    write(M/'draw157.json',out);print(out,flush=True)

if __name__=='__main__':
    if sys.argv[1]=='draw':draw()
    else:
        from run152 import PY,env,B
        subprocess.run([PY,'-Bu',__file__,'draw'],env=dict(env(stage),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1'),cwd=B,check=True)
