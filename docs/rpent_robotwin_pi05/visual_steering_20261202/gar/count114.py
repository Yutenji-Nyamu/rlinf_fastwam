"""Read per-episode outputs. Superseded or draft points are counted at issue time."""
from collections import Counter
from pathlib import Path
import json,sys

def count(row):
    # Per phase the arms have 3 distinct timed targets each. Both jaw ramps have two edges.
    arms = [31,49,88,88+52,88+65,88+131]
    jaw = [49,64,88+67,88+81]
    for issue,name,offsets in row['events']:
        target = jaw if name == 'release' else arms
        target.extend(227+issue+offset for offset in offsets)
    times = arms+jaw
    rolling=max(sum(i<t<=i+50 for t in times) for i in range(row['steps']))
    return len(arms),len(jaw),rolling


def summary(rows):
    assert len(set(r['seed'] for r in rows))==len(rows)==192
    report=dict(n=len(rows),ok=sum(r['ok'] for r in rows),
        after=sum(r.get('inside',False)for r in rows),
        failed=[r['seed']for r in rows if not r['ok']],
        steps=sum(r['steps']for r in rows),
        events=Counter(name for r in rows for i,name,v in r['events']))
    for key,vals in zip(('arm_goals','jaw_times','peak_per_50'),zip(*map(count,rows))):
        report[key]=dict(sorted(Counter(vals).items()))
    return report


if __name__=='__main__':
    data=json.loads(Path(sys.argv[1]).read_bytes())
    for key,rows in data.items():
        if key not in ('teacher','detour','direct'):
            print(key,summary(rows))
