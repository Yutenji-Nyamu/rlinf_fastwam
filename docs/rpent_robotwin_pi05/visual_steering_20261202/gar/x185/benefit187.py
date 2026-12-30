"""Run on scores produced by the original paired X186 50k evaluation."""
import sys, json
from pathlib import Path
f=Path(sys.argv[1])
def read(p):return json.loads(p.read_bytes())
raw=[]
for t in range(5):
 for v in read(f/f'core-{t}.json')['rows']:
  r=read(f/'reactive'/str(t)/'5'/str(v['seed'])/'result.json')
  req=[j['request']['gar']for j in r['events']]
  guided=[j for j in req if j.get('goals')]
  used=[z['decision']['gar']['goals'] for z in r['calls'] if z['decision']['gar']['goals']]
  raw.append(dict(used=len(used),n_used=sum(map(len,used)),t=t,seed=v['seed'],outside=v['outside_pool'],a=v['autonomous'],r=v['reactive'],stable=r['stable']and r['success'],replans=len(guided),goals=[len(z['goals'])for z in guided],kinds=[[k.get('role')for k in z['goals']]for z in guided]))
def summary(rows):
 return dict(n=len(rows),wins=sum(r['r']for r in rows),stable=sum(r['stable']for r in rows),rescued=sum(r['r']and not r['a']for r in rows),lost=sum(r['a']and not r['r']for r in rows),goals=sum(sum(r['goals'])for r in rows))
assert len(raw)==240
print(json.dumps(dict(splits={k:[summary([r for r in raw if (2 if r['used'] else int(r['replans']>0))==v and r['t']==t])for t in range(5)]+[summary([r for r in raw if (2 if r['used'] else int(r['replans']>0))==v])]for k,v in [('applied',2),('rejected',1),('untouched',0)]},rows=raw)))
