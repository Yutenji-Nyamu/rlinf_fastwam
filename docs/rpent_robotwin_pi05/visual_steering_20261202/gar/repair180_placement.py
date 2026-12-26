"""Read the first recovery proposal for episodes that failed at placement."""
import numpy as np,json
from pathlib import Path
Z=Path(__file__).resolve().parent
H=Z.parents[1]/'handoff174/style-selection159'
rows=json.loads((Z/'repair180_reasons.json').read_bytes())['cases']
out=[]
for case in rows:
    ch,s=case['channel'],case['seed']
    p=next((H/'rollouts').glob(f'style{ch}-*-reactive-90000-*/formal/A/seed-{s}'))
    if not case['rejections']:continue
    r=next(t for t in map(json.loads,(p/'reaction.jsonl').read_bytes().splitlines())if t['outcome']=='rejected')
    attempt=r['attempts'][1]
    if attempt['why']!='loss_of_grip':continue
    at=r['start']
    q=np.load(p/f'candidate-{at:04}-0.npy')
    a=np.load(p/f'proposal-{at:04}.npy')
    rec=dict(channel=ch,seed=s,start=at,targets=[])
    for goal in attempt['goals']:
        slot=goal['slot']
        o=goal['offset']
        target=np.array(goal['values'])
        def error(mat):
            delta=np.abs(mat[slot-1,o:o+len(target)]-target)
            return round(float(np.rad2deg(delta).max()if len(target)>1 else delta[0]),4)
        rec['targets'].append(dict(role=goal['role'],slot=slot,base_error=error(a),guided_error=error(q)))
    out.append(rec)
assert len(out)==8
(Z/'repair180_placement.json').write_text(json.dumps(out))
print(out)
