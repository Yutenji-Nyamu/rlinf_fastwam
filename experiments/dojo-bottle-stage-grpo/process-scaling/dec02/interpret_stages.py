"""Pair fixed-layout evaluations and relate native training stage times to GRPO credit."""
import json
import math
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import mean, median
import sys

def stages(rows):
    return [sum(r[3]>=k for r in rows) for k in (1,2,3,4)]

def brief(rows):
    thirds=[r for r in rows if r[6]>0]
    return dict(reached=stages(rows),won=sum(r[1] for r in rows),
        thirds=median(r[6] for r in thirds),
        by_remaining=[[sum(r[1] for r in thirds if lo<=700-r[6]<=hi), sum(lo<=700-r[6]<=hi for r in thirds)] for lo,hi in [(0,99),(100,249),(250,700)]])

def paired(a,b):
    x={r[0]:r for r in a}; y={r[0]:r for r in b}; assert x.keys()==y.keys()
    diff=[y[i][6]-r[6] for i,r in x.items() if min(r[6],y[i][6])>0]
    return dict(gain=sum(y[i][1] and not r[1] for i,r in x.items()), loss=sum(r[1] and not y[i][1] for i,r in x.items()),
        same_thirds=len(diff), delta3_median=median(diff), earlier=sum(d<0 for d in diff),later=sum(d>0 for d in diff),
        by_bottles_when_lost=dict(Counter(y[i][3] for i,r in x.items() if r[1] and not y[i][1])))

def compare(groups):
    out=[]
    for stage in range(4):
        count=0; mixed=0;timed=0; mixed_with_time=0; total=0
        pairs_reversed=0; rel=[]; energy=0; base_energy=0
        for group in groups:
            assert len(group)==8 and len(set(r[0] for r in group))==1
            eligible=[]
            for r in group:
                stamps=r[4:7]; start=0 if stage==0 else stamps[stage-1]
                if start<0:continue
                hit=stamps[stage] if stage<3 else (r[2] if r[1] else -1)
                decision=50*math.ceil(start/50)
                end=hit if hit>0 else r[2]
                chunks=math.ceil((end-decision)/50)
                if chunks<=0:continue
                eligible.append((hit,hit-start,chunks))
            completed=[x for x in eligible if x[0]>0]
            nw=len(completed); n=len(eligible); total+=1
            is_mixed=0<nw<n
            mixed+=is_mixed
            if is_mixed:
                var=nw*(n-nw)/n/(n-1)
                pos=(1-nw/n)/(math.sqrt(var)+1e-6)
                neg=(-nw/n)/(math.sqrt(var)+1e-6)
                base_energy+=sum((abs(pos) if a>0 else abs(neg))*c for a,_,c in eligible)
            if nw<2 or min(x[0] for x in completed)==max(x[0] for x in completed): continue
            timed+=1
            mixed_with_time+=is_mixed
            avg=mean(x[0] for x in completed)
            scale=min(1,pos) if is_mixed else 1
            for a,d,chunks in completed:
                delta=abs((a-avg)/700*scale);rel.append(delta);energy+=delta*chunks
            for (a,d,_),(b,e,_) in combinations(completed,2):
                if a!=b and d!=e:
                    count+=1;pairs_reversed+=(a-b)*(d-e)<0
        out.append(dict(stage=stage+1,groups=total,mixed=mixed,timed=timed,all_success_with_time=timed-mixed_with_time,comparable_pairs=count,reversed=pairs_reversed,
                        median_abs_time=round(median(rel),4) if rel else None,sum_abs_time=round(energy,1),sum_abs_stage=round(base_energy,1)))
    return out

if __name__=='__main__':
    src=Path(sys.argv[1]); data=json.loads(src.read_bytes())
    training=json.loads((src.parent/'training.json').read_bytes())
    ev={int(k):v for k,v in data['eval'].items()}; tr={g:{round(t,2):r for t,r in v} for g,v in data['train'].items()}
    official={i['round']:i['won'] for i in training['eval'] if 'won' in i}
    assert all(sum(r[1] for r in v)==official[k] for k,v in ev.items() if k in official)
    latest=max(ev); previous=max(n for n in ev if n<latest)
    out={'eval':{k:{**brief(a),**paired(ev[0],a)} for k,a in ev.items()},'paired_best_to_latest':paired(ev[10],ev[latest])}
    rounds=[]
    for a in training['rounds']:
        rows=[]
        for wave in a['waves']:
            for key,pair in zip(['5','6'],wave):
                records=tr[key][round(pair[1],2)]
                rows.extend(records[i:i+8] for i in range(0,len(records),8))
        if sum(len(g) for g in rows)==256 and sum(r[1] for g in rows for r in g)==a['won']:
            rounds.append((a['round'],rows))
    for key, selected in [('early',rounds[:5]),('late',rounds[-5:]),('all',rounds)]:
        groups=[g for _,gs in selected for g in gs]; rows=[r for g in groups for r in g]
        out[key]=dict(rounds=[i for i,_ in selected],summary=brief(rows),stage_time=compare(groups))
    out['fields']={'reached':'counts reaching bottle milestones 1/2/3/4, fourth can precede both arms home',
        'won':'official complete success incl. arm return','thirds':'median action step of third bottle among episodes reaching three',
        'by_remaining':'[success, count] after reaching third, by 0-99 / 100-249 / 250-700 actions left',
        'delta3_median':'paired median third-bottle step difference versus reference among layouts reaching third at both evaluations',
        'paired_best_to_latest':'compare round 10 with latest round, across fixed layouts',
        'reversed':'among same-layout successful stage trajectories, cumulative arrival and local duration rank in opposite orders, excluding ties',
        'sum_abs_time':'sum abs(time-credit correction) over eligible native decision chunks (reconstructed)',
        'sum_abs_stage':'sum abs(completion credit) over eligible native decision chunks (reconstructed)'}
    output=src.with_name('stage-summary.json')
    output.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(latest=[latest,out['eval'][latest]],best=out['eval'][10],all=out['all']['stage_time'],late=out['late']['summary'])))
