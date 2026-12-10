"""Counterfactual wall clock at the two inter-wave barriers on completed sorting panels."""
from pathlib import Path
from size_runtime import B,EVALUATION
from size_official_cohort import read,save

def measure():
    cases=[]
    for path in sorted(EVALUATION.glob('*-train-origin192-v1/formal/A/summary.json')):
        summary=read(path); folder=path.parent
        if summary['n']!=192 or 'cabinet' in summary['label']:continue
        groups={i:[] for i in (5,6)}
        for file in sorted(folder.glob('wave-*.json')):
            r=read(file)
            if r['code'] or len(r['completed'])!=48:continue
            groups[r['card']].append((int(file.stem.split('-')[1]),r))
        if [len(v) for v in groups.values()]!=[2,2]:continue
        by_card=[[r['seconds'] for _,r in sorted(v)] for v in groups.values()]
        seeds=[s for v in groups.values() for _,r in v for s in r['completed']]
        if len(seeds)!=len(set(seeds)) or len(seeds)!=192:raise ValueError(summary['label'])
        barrier=sum(max(d) for d in zip(*by_card))
        independent=max(map(sum,by_card))
        cases.append(dict(model=summary['label'],durations=by_card,barrier_seconds=barrier,
                          same_placement_seconds=independent,recoverable_seconds=barrier-independent))
    out=dict(panels=cases,observed_barrier_s=sum(r['barrier_seconds'] for r in cases),
             recoverable_s=sum(r['recoverable_seconds'] for r in cases))
    save(B/'public/size-sort-wave-tail.json',out)
    print([(r['model'].split('-train-origin')[0],round(r['recoverable_seconds'],1)) for r in cases])
    print(out['observed_barrier_s'],out['recoverable_s'])
if __name__=='__main__':measure()
