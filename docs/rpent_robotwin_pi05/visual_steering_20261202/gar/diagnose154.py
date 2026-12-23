"""Summarize all first-failure indicators and replay-backed remedies at 44k."""
from pathlib import Path
from collections import Counter
import json,sys,csv,statistics
src,out=map(Path,sys.argv[1:3])
d=json.loads((src/'case154-44000.json').read_bytes())
rows={int(k):{int(i):r for i,r in v.items()}for k,v in d['rows'].items()}
assert len(rows)==11 and len(set.intersection(*(set(v)for v in rows.values())))==192
tests=json.loads((src/'interventions154.json').read_bytes())
def mode(r):
    if r['move50_mm']>60:return 'drift_50'
    if r['sustained_mm']<45:return 'low'
    v=r['release']
    if v and v[3]>65 and v[2]<65:return 'off_center'if v[4]>60 else 'near_center'
    return 'other'
def fmt(v):
    return round(v,2)if v is not None else ''
m=statistics.median
cases=[v for z in rows.values()for v in z.values()]
summary={}
for label,rec in [('all',cases),('failed',[v for v in cases if not v['ok']])]:
    summary[label]=dict(n=len(rec),run=round(sum(v['seconds']for v in rec),2),decision=round(sum(v['cpu']for v in rec),2),
              actions=sum(v['steps']for v in rec),calls=sum(v['calls']for v in rec),videos=sum(v['video']for v in rec))
with (out/'failed154.tsv').open('w',encoding='utf8',newline='')as f:
    writer=csv.writer(f,delimiter='\t',lineterminator='\n')
    writer.writerow('channel seed normal_ok indicator drift50_mm held_height_mm first_close hand_gap_mm opening_step xy_mm z_mm route_events stable_intervention'.split())
    for k,z in sorted(rows.items()):
        lost=[i for i,r in z.items()if not r['ok']and rows[5][i]['ok']]
        both=[i for i,r in z.items()if r['ok']and rows[5][i]['ok']]
        summary[k]=dict(lost=Counter(mode(z[i])for i in lost),matched=len(both),longer_near=sum(z[i]['pick_near']>rows[5][i]['pick_near']for i in both if z[i]['pick_near'] is not None and rows[5][i]['pick_near'] is not None),
           seconds=round(sum(v['seconds']for v in z.values()),2),decision=round(sum(v['cpu']for v in z.values()),2))
        for i,r in sorted(z.items()):
            if r['ok']:continue
            t=r['release']or[None]*7
            action=[str(a[0])+' '+str(a[2])+' '+str(a[3]) for a in r['events'][:3]]
            rescue=[n for x in tests if x['k']==k and x['seed']==i for n,v in x['results'].items()if isinstance(v,dict) and v['stable']and v['ok']]
            writer.writerow([k,i,int(rows[5][i]['ok']),mode(r),fmt(r['move50_mm']),fmt(r['sustained_mm']),r['close'][0],fmt(r['close'][2]),t[0],fmt(t[4]),fmt(t[5]),' | '.join(action),','.join(rescue)])
(out/'diagnosis154.json').write_text(json.dumps(summary,indent=1)+'\n')
print(summary['all'],summary['failed'])
