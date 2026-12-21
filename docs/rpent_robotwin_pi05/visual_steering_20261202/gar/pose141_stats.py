"""Given a directory containing the four P141 JSON arrays and track137.npz, produce compact stats."""
import json
from pathlib import Path
import sys
import numpy as np

p=Path(sys.argv[1])
g=Path(__file__).parent

def keyed(items):
    d={int(r['seed']):r for r in items}
    assert len(d)==len(items)
    return d

def read(name):
    return keyed(json.loads((p/f'pose141{name}.json').read_bytes()))

priv=read('priv')
rgb=read('rgb')
more=read('more')
prior=read('prior')
geom=keyed(json.loads((g/'pose140.json').read_bytes())['rows'])
pairs=keyed(json.loads((g/'paired136.json').read_bytes())['rows'])
assert set(priv)==set(geom)==set(rgb)|set(more) and not set(rgb)&set(more)
assert len(priv)==192 and len(pairs)==34 and len(rgb)==33
z=np.load(p/'track137.npz')
old={s:r['old'] for s,r in {**rgb,**more}.items()}
new={s:r['edges'] if 'edges' in r else r['old'] for s,r in {**rgb,**more}.items()}
hybrid={**new,**prior}
assert max(abs(r['q6']-geom[s]['wrist'][1])for s,r in old.items())<.001

def stats(diff):
    x=np.abs(diff)
    return {'median_p90_max_deg':np.round(np.percentile(x,[50,90,100]),4).tolist(),
            'over30':int((x>30).sum())}

def result(items):
    return {'n':len(items),'held_and_lifted':sum(r['ok'] for r in items.values()),
            'failures':sorted(s for s,r in items.items()if not r['ok']),
            'median_lift_mm':round(float(np.median([r['lift']for r in items.values()])),3)}

def expert(seed,stage):
    row=pairs[seed]
    return np.degrees(z['e'+str(row['episode'])][row[stage][0],:6])

teachers={s:r['replay']for s,r in priv.items()}
sources={'old':{s:r['wrist'][0]for s,r in geom.items()},
         'geometry':{s:r['q6']for s,r in old.items()},
         'edges':{s:r['q6']for s,r in new.items()},
         'proposal':{s:r['q6']for s,r in hybrid.items()},
         'privileged':{s:r['commands']['pick'][5]for s,r in priv.items()}}
out={
 'metric':'Joint 6 absolute command error (degrees). First grasp test = two finger contacts and vertical lift >80 mm at action 88. Peak = max horizontal drift to action 49 in mm.',
 'matched':{n:stats([qq[s]-expert(s,'pick')[5]for s in pairs])for n,qq in sources.items()},
 'joint_max_deg':{k:np.round(np.max([abs(np.array(priv[s]['commands'][k])-expert(s,k))for s in pairs],axis=0),4).tolist()for k in ('approach','pick')},
 'privileged_reference':{n:stats([qq[s]-sources['privileged'][s]for s in priv])for n,qq in sources.items()},
 'replay':{'privileged':result(teachers),'geometry':result(old),'edges':result(new),'proposal':result(hybrid),
           'cube_geometry':result({s:old[s]for s in rgb}),'cube_edges':result({s:new[s]for s in rgb}),
           'bread_coffee_edges':result({s:new[s]for s in prior}),'bread_coffee_proposal':result(prior)},
 'columns':['seed','name','contact','expert_q6',*sources,'teacher_lift','edges_lift','geometry_peak','edges_peak','proposal_lift'],
 'rows':[]}
for s,r in sorted(priv.items()):
    out['rows'].append([s,r['name'],r['idx'],round(float(expert(s,'pick')[5]),4)if s in pairs else None,
                        *(round(qq[s],4)for qq in sources.values()),teachers[s]['lift'],new[s]['lift'],
                        old[s]['peak'],new[s]['peak'],hybrid[s]['lift'] if s in prior else None])
print(json.dumps(out,ensure_ascii=False,separators=(',',':')))
