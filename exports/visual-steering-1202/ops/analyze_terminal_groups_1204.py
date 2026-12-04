"""Evaluate terminal-only learning signal on already-recorded FP32 GRPO groups."""
import collections,json
from pathlib import Path
base=Path(__file__).resolve().parents[1]
native=json.loads((base/'public/grpo-native-stages-1204.json').read_text())
curves=json.loads((base/'public/grpo-training-records-1204.json').read_text())
tr={g:{round(t,2):rows for t,rows in waves} for g,waves in native['train'].items()}
matched=[]
for r in curves['rounds']:
    groups=[]
    for wave in r['waves']:
        for gpu,pair in zip(['5','6'],wave):
            rows=tr[gpu].get(round(pair[1],2),[])
            groups.extend(rows[i:i+8] for i in range(0,len(rows),8))
    if sum(map(len,groups))==256 and sum(v[1] for g in groups for v in g)==r['won']:
        assert all(len(g)==8 and len({v[0] for v in g})==1 for g in groups)
        matched.append((r['round'],groups))
out={}
for name,lo,hi in [('early',1,10),('late',38,47),('all',1,47)]:
    gs=[g for n,groups in matched if lo<=n<=hi for g in groups]
    counts=collections.Counter(sum(int(v[1]) for v in g) for g in gs)
    informative=sum(counts[k] for k in range(1,8))
    out[name]=dict(groups=len(gs),successes_per_group=dict(sorted(counts.items())),
        mixed_success_failure_groups=informative,mixed_fraction=informative/len(gs),
        all_failure_groups=counts[0],all_success_groups=counts[8])
out['meaning']='Counterfactual signal availability only; no model update or predicted performance. Each group shares an initial layout.'
(base/'public/grpo-terminal-group-signal-1204.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out))
