import collections,json
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
out={'sources':{},'labels':{},'unmarked_active':[]}
for task in ['lift_pot','dump_bin_bigbin','adjust_bottle']:
    out['sources'][task]=(B/f'robotwin-source-cache/envs/{task}.py').read_text()
for task,ep in [('lift_pot',0),('lift_pot',3),('dump_bin_bigbin',0),('dump_bin_bigbin',48),('adjust_bottle',32)]:
    out['labels'][f'{task}/{ep}']=json.loads((D/f'annotations/{task}/episode_{ep:06d}.json').read_text())
for p in (D/'annotations').glob('*/episode_*.json'):
    a=json.loads(p.read_text())
    if any(s['arms'] and not s.get('verified_events') and not s.get('operation_points') and
           any(x in s['semantic_phase'] for x in ('lift','grasp','place','press','open','transport','shake')) for s in a['segments']):
        out['unmarked_active'].append(dict(task=a['task'],episode=a['episode_index']))
out['unmarked_counts']=dict(collections.Counter(x['task'] for x in out['unmarked_active']))
print(json.dumps(out,ensure_ascii=False))
