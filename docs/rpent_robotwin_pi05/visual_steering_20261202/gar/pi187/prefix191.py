"""First 16 new scenes. Count completed invocations through the first real 160 physical steps."""
from pathlib import Path
import json
import budget191 as b
P=b.W/'priority191'
G=b.T/'pure188'
V=b.V.parent
D100=b.V/'ten-mid-gar187-five-100000'
doc=b.read

import collections
p=P
x=doc(G/'order191.json')
joints={(r['t'],r['s']):r for r in doc(p/'physics-audit.json')}
rpt=[];ddir=V/'pure188'
pairs=set(tuple(v)for v in x['order'][:16])
streams=collections.defaultdict(list)
for f in ddir.glob("*.query"):
 if f.stat().st_mtime<x['at']:continue
 k=tuple(map(int,f.name.split('-pi.')[0].split('-')))
 if k in pairs:streams[k].append(f)
for t,s in x['order'][:16]:
 z=G/f'{t}-{s}/result.json'
 if z.exists():
  rh=doc(z);tr=rh['history']
 else:
  q=sorted(streams[t,s],key=lambda f:f.stat().st_mtime)
  tr=[]
  for k in q:
   j=doc(k)
   if j['trace']:
    assert j['trace'][-1]['steps']==j['obs']['steps']
    tr.append(j['trace'][-1])
   if j['obs']['steps']>=160:break
 if not tr or tr[-1]['steps']<160:continue
 count=next(i+1 for i,r in enumerate(tr)if r['steps']>=160)
 v=joints[t,s]
 if v['end']<160:continue
 ok=next((i+1 for i,(z,_,l) in enumerate(v['timeline']) if z+l>=160),v['n'])
 assert all(tr[i]['steps']>=tr[i-1]['steps']for i in range(1,count))
 native_steps=[0]+[e['steps']for e in tr[:count]]
 types=collections.Counter('act' if native_steps[i+1]>native_steps[i] else 'obs' if e['receipt']['tool']in ('sample_world_xyz','observe_stage') else 'empty' for i,e in enumerate(tr[:count]))
 total=lambda name:sum(k['stats']['usage'][name] for k in tr[:count])
 cost=total('input_tokens');co=doc(D100/f'{t}-{s}-pi/result.json')['history'][:ok]
 rpt.append((t,s,count,ok,types['obs'],types['empty'],cost,sum(z['answer']['usage']['input_tokens']for z in co),sum(x['receipt']['seconds']for x in tr[:count]),sum(x['stats']['seconds']for x in tr[:count])))
print('160',len(rpt),[round(sum(c),1) for c in list(zip(*rpt))[2:]],[(r[0],r[1],r[2],r[3])for r in rpt])
