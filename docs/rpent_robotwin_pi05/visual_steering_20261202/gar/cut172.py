"""Temporal summary from actual 50-step closed-loop runs. Ceil counts assume the same trace.
Pass the directory containing selected152.json. CPU and read-only.
"""
import json,sys,math,statistics
from pathlib import Path
from collections import Counter


def audit(directory):
    result={}
    for x in json.loads((directory/'selected152.json').read_bytes()):
        if x['step']!=93000:
            continue
        total = Counter()
        reasons=Counter()
        times=[]
        for f in Path(x['results']).glob('seed-*/result.json'):
            one=json.loads(f.read_bytes())
            chunks=list(map(json.loads,f.with_name('chunks.jsonl').read_text().splitlines()))
            react=list(map(json.loads,f.with_name('reaction.jsonl').read_text().splitlines()))
            steps=one['steps']
            assert chunks[-1]['end']==steps
            times.append(float(one['seconds']))
            prefix = [a for a in chunks if a['end']-a['start']<50 and a['end']<steps]
            cuts=[r for r in react if r['outcome']=='prefix']
            rejects=[r for r in react if r['outcome']=='rejected']
            first=[r for r in cuts if r['decision']['cut']<50]
            if cuts: reasons[cuts[0]['decision']['reason']]+=1
            total.update(episodes=1, success=int(one['native_success']), segments=len(chunks),
                         ceil50=math.ceil(steps/50),ceil100=math.ceil(steps/100),
                         interrupted=int(bool(prefix)),early_cut=int(bool(first)),
                         first50_and_failed=int(bool(first)and not one['native_success']),
                         prefix_episodes=int(bool(cuts)), rejection_episodes=int(bool(rejects)),
                         timeout_length=int(steps==700))
        assert total['episodes']==192
        result[x['channel']]=dict(total,first_reason=reasons,calls=x['calls'],
            median_lane_seconds=round(statistics.median(times),3),sum_lane_seconds=round(sum(times),2))
    return result


if __name__=='__main__':
    print('REPORT172',json.dumps(audit(Path(sys.argv[1]))))
