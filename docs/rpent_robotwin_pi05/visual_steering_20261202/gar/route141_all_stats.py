"""Summarize decisions and physical takeovers separately from immutable original scores."""
import json,sys
from pathlib import Path
from collections import Counter
import numpy as np
from route141_all_early import jobs
from route141_all_policy import need_hold
from route141_all_push import plans


def read(f):
    return json.loads(f.read_bytes())


def labels(root):
    archive=np.load(root/'route140_geo.npz')
    return {k:bool(v[0,-1]) for k,v in archive.items()}


def fields(v):
    if v is None or 'action' not in v:return None
    a=v['action']
    p=v['probes'][-1]
    ok=bool(a['route']!='review' and p.get('success',False))
    return [a['reason'],a['first'],a['cut'],a['route'],len(v['probes']),ok,p.get('steps'),
            p.get('stop',a.get('veto')),p.get('hold')]


def report(rows,outcomes):
    counts=Counter()
    by_reason={}
    by_group={}
    leftover=[]
    cases=[]
    for key,original in outcomes.items():
        group,seed=key.rsplit('_',1)
        val=fields(rows.get(key))
        r=val[0] if val else 'none'
        for c in (counts,by_reason.setdefault(r,Counter()),by_group.setdefault(group,Counter())):
            c['total']+=1
            c['failed' if not original else 'success']+=1
            if val:
                c['hit' if not original else 'false_alert']+=1
                c['probes']+=val[4]
                c['review']+=int(val[3]=='review')
                c['recovered' if not original else 'preserved']+=int(val[5])
                c['usable_failed']+=int(val[3]!='review' and not val[5])
            elif not original:c['miss']+=1
        if not original:
            cases.append(int(seed))
            if not val or not val[5]:leftover.append(key)
    return dict(counts=counts,by_reason=by_reason,by_group=by_group,
                remaining=sorted(leftover),failed_distinct_seeds=len(set(cases)))


def summarize(directory):
    local=Path(__file__).parent
    truth=labels(directory)
    assert len(truth)==2880 and sum(truth.values())==2627
    filtered=read(directory/'route141_all_filter.json')
    shortlist={s+'_'+n for s,d in filtered.items() for n in d}
    rows=read(directory/'route141_all.json')
    rows.update(read(directory/'route141_all_ok.json'))
    assert len(filtered)==15 and set(rows)==shortlist
    assert not any('failed' in v for v in rows.values())
    assert {k for k,v in truth.items() if not v}<=set(rows)
    previous=read(local/'route141_verified.json')['events']
    # Two complete 44k groups have pre-existing contact replays for every episode.
    compared=0
    for k in truth:
        step,budget,seed=k.split('_')
        if step!='44000' or budget not in ('0','4'):continue
        before=previous.get('44-'+budget+'_'+seed)
        after=fields(rows.get(k))
        assert bool(before)==bool(after)
        if before:
            assert [before[i] for i in ('reason','first','cut','route')]==after[:4]
            assert [before['reached'],before['end_step']]==after[5:7]
        compared+=1
    assert compared==384
    early=read(directory/'route141_all_cand.json')
    cache=np.load(directory/'route140_geo.npz')
    expected=jobs(cache,rows)
    assert len(expected)==30
    hold=read(local/'route140_hold.json')
    block_only={k for k in cache.files if need_hold(cache[k][52:103])}
    assert block_only==set(hold)
    prior={k for k,v in rows.items() if v['alarm'] and v['alarm']['first']<=200}
    used=block_only-prior
    assert max(v['error'] for v in hold.values())<1e-5
    extra=read(directory/'route141_all_cand2.json')
    expected.update(plans(directory))
    early.update(extra)
    assert set(early)==set(expected)
    for k,r in early.items():
        a=r['action']
        assert all(a[i]==expected[k][i] for i in ('reason','first','cut'))
        if a['reason']=='low_slip':
            assert rows[k]['alarm']['reason']=='slip'
    errors=[v['error'] for v in rows.values()]
    p_errors=[p['error'] for v in [*rows.values(),*early.values()] for p in v.get('probes',[])]
    assert max(errors+p_errors)<1e-5
    # An earlier retry first used the initial CPU probe, which must also be counted.
    for k,v in early.items():
        if v['action']['reason']=='earlier_clear':
            v['probes']=rows[k]['probes']+v['probes']
    main=report(rows,truth)
    revised=report(dict(rows,**early),truth)
    changes={}
    for k in early:
        b=fields(rows.get(k))
        a=fields(early[k])
        changes[k]=dict(original=truth[k],before=b,earlier=a)
    # Distinct CPU run, invoking route() on one proposal at a time.
    independent=read(directory/'route141_all_unified.json')
    assert set(changes)<=set(independent)
    checks={}
    for k,v in independent.items():
        score=fields(v)
        baseline=fields(early.get(k,rows.get(k)))
        assert score==baseline and v['error']<1e-5
        assert all(probe['error']<1e-5 for probe in v['probes'])
        if v['holds']:
            assert k in used and v['holds']==[hold[k]['hold'][-1][1]]
        checks[k]=dict(issued=score,settled_mm=v['holds'])
    timings=[fields(early.get(k,rows.get(k)))[6] for k,ok in truth.items() if not ok]
    assert all(t is not None for t in timings)
    push=read(directory/'route141_all_push.json')
    assert len(push)==15
    assert all(s+'_'+n in rows for s,d in push.items() for n in d)
    return dict(coverage=dict(initial=len(truth),physical_screens=len(rows),
                  original_success_screens=sum(truth[k] for k in rows),
                  cpu_steps=sum(v['steps'] for v in rows.values()),
                  max_measurement_error=max(errors),max_prefix_error=max(p_errors),
                  crosscheck_44k=compared),
                recovered_step=dict(median=int(np.median(timings)),max=max(timings),
                    more_than_400=sum(t>400 for t in timings)),
                single_block_checks=dict(sorted(checks.items())),
                first_push_cases=sum(len(x) for x in push.values()),
                eligible_200=len(hold),settle_requests=len(used),previous=main,candidate=revised,
                columns=['reason','block_start','cut','route','candidate_count',
                         'achieved','end','stop','settle_200'],
                changes=dict(sorted(changes.items())),
                events={k:[truth[k],fields(v)] for k,v in sorted(rows.items())})


if __name__=='__main__':
    print(json.dumps(summarize(Path(sys.argv[1])),ensure_ascii=False,indent=1))
