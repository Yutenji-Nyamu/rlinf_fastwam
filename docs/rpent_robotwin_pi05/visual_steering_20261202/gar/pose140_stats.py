"""Summarize paired CPU wrist interventions against official expert anchors.
Pass consolidated P140 probe rows as two JSON arrays, the archive and the model trace.
"""
import json
from pathlib import Path
import sys
import numpy as np


def summarize(root, replays, samples):
    rows=sorted(replays,key=lambda v:v['seed'])
    allrows={r['seed']:r for r in rows}
    assert len(rows)==len(allrows)==192
    paired=json.loads((root/'paired136.json').read_bytes())['rows']
    assert len(paired)==34
    def stats(array):
        x=np.asarray(array)
        return dict(n=len(x),p50_p90_max=np.percentile(x,[50,90,100]).round(3).tolist(),over30=int((x>30).sum()))
    def runs(recs):
        return dict(n=len(recs),jump=float(np.round(np.median([v['jump']for v in recs]),3)),
                    peak=float(np.round(np.median([v['peak']for v in recs]),3)),
                    end=float(np.round(np.median([v['end']for v in recs]),3)),
                    contact=sum(r['both']==20 for r in recs),
                    both_near=sum(r['both']==20 and r['end']<50 for r in recs))
    def score(i):
        err=[abs(allrows[r['seed']]['wrist'][i]-r['wrist_deg'][0]) for r in paired]
        traces=[r['runs'][str(round(r['wrist'][i]-r['wrist'][0]))] for r in rows if r['runs']]
        return dict(changes=sum(r['wrist'][i]!=r['wrist'][0] for r in rows),expert=stats(err),
                    largest_expert_errors=[(r['seed'],round(e,2))for e,r in zip(err,paired)if e>30],
                    free=stats([abs(r['wrist'][i]-r['free'])for r in rows]),archive=runs(traces))
    for r in samples:
        w=allrows[r['seed']]['wrist']
        assert r['delta']==round(w[2]-w[0]),r['seed']
    return dict(columns='wrist in degrees, order old, geometry, prior. free is K0 q6 at step 49. jump in degrees. peak and end are maximum displacement in first 50 and displacement at action 100, mm. both is double-contact ticks of 81-100.',
                aggregate={k:score(i) for i,k in enumerate(('old','geometry','prior'))},
                maximum_tip_shift_mm=max(r['drift_mm'] for r in rows),
                model={k:runs([r[k]for r in samples]) for k in ('old','new')},
                model_replay=samples,rows=rows)


def gate(summary, traces):
    from pose140 import check_proposal
    accepted=[]; rejected=[]; passed=[]
    for row in summary['rows']:
        if not row['runs']:
            continue
        seed=row['seed']
        delta=round(row['wrist'][2]-row['wrist'][0])
        if delta:
            if check_proposal(traces[f'{seed}_4'][:50,15:29], delta):
                accepted.append(seed)
            else:
                rejected.append(seed)
                delta=0
        run=row['runs'][str(delta)]
        passed.append(run['both']==20 and run['end']<50)
    return dict(n=len(passed), accepted=accepted, rejected=rejected, both_near=sum(passed))


if __name__=='__main__':
    summary=summarize(Path(__file__).parent,*[json.loads(Path(s).read_bytes()) for s in sys.argv[1:3]])
    if len(sys.argv)>3:
        with np.load(sys.argv[3]) as traces:
            summary['gate']=gate(summary,traces)
    print(json.dumps(summary,indent=1))
