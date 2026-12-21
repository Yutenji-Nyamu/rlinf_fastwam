"""Paired M10 and M1 reports. No trajectory or score reuse. Run after the full audit."""
import json, sys, statistics as st
from pathlib import Path
from timing134 import measure,read


def summarize(sel):
    spec=read(sel/'selected.json')
    timing=measure(sel,spec)
    d=sel/'rollouts'/spec['label']/'formal/A'
    calls={}
    batches=[]
    for f in sorted(d.glob('batches-g?.jsonl')):
        part=[json.loads(l)for l in f.read_text().splitlines()]
        for r in part:
            batches.append(r)
            for it in r['requests']:
                assert it['numerical_width']==16
                k=(it['seed'],it['call'])
                if k in calls: raise ValueError('Repeated call')
                calls[k]=it['noise_seed']
    steps=set()
    marks={}
    for f in d.glob('seed-*/result.json'):
        s=read(f)
        init=read(f.with_name('initial.json'))
        steps.add(init['denoising_steps'])
        assert init['limit']==700 and init['horizon']==50
        marks[s['seed']]=int(s['steps']) if s['native_success'] else None
    assert len(marks)==192 and len(steps)==1
    timing.update(denoise=steps.pop(),success400=sum(v is not None and v<=400 for v in marks.values()),
                  median_finish=st.median([v for v in marks.values() if v]) if any(marks.values()) else None,
                  batches=len(batches),service_median_ms=round(1000*st.median(r['seconds'] for r in batches),2),
                  service_seconds_sum=round(sum(r['seconds'] for r in batches),2),
                  valid_requests=len(calls),mean_batch=round(len(calls)/len(batches),2))
    return timing,marks,calls


def compare(teacher,baseline,student=None):
    all_runs=[summarize(Path(f))for f in (teacher,baseline,student)if f]
    assert [a['denoise'] for a,_,_ in all_runs]==[10]+[1]*(len(all_runs)-1)
    assert all_runs[0][0]['step']==all_runs[1][0]['step']==50000
    pairs=[]
    for (a,left,x),(b,right,y) in zip(all_runs,all_runs[1:]):
        assert left.keys()==right.keys()
        shared=set(x)&set(y)
        assert all(x[k]==y[k] for k in shared)
        pairs.append(dict(common_calls=len(shared),
            gained=sorted(k for k in left if not left[k] and right[k]),
            lost=sorted(k for k in left if left[k] and not right[k]),
            failed_both=sorted(k for k in left if not left[k] and not right[k])))
    return dict(runs=[r for r,_,_ in all_runs],pairs=pairs)
if __name__=='__main__':print(json.dumps(compare(*sys.argv[1:]),indent=2))
