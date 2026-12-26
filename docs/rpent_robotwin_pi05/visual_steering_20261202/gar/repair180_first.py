"""Contrast first guided corrections for the completed GAR 90k benchmark. Pure audit of stored arrays."""
import numpy as np,json
from pathlib import Path
Z=Path(__file__).resolve().parent
H=Z.parents[1]/'handoff174/style-selection159'
out=[]
for r in json.loads((H/'matrix175.json').read_bytes())['records']:
    if int(r['label'].split('-')[4])!=90000:continue
    c=int(r['label'].split('-')[0][5:])
    for file in (H/'rollouts'/r['label']/'formal/A').glob('seed-*/result.json'):
        p=file.parent
        res=json.loads(file.read_bytes())
        for record in map(json.loads,(p/'reaction.jsonl').read_bytes().splitlines()):
            opts=[q for q in record['attempts']if q['mode']=='guided']
            if not opts:continue
            attempt=opts[0]
            at=record['start']
            q=np.load(p/f'candidate-{at:04}-0.npy')
            rec=dict(channel=c,seed=res['seed'],start=at,targets=[],success=res['native_success'],
                     verdict=attempt['why'],route=record['decision']['route'])
            for goal in attempt['goals']:
                slot=goal['slot']
                o=goal['offset']
                target=np.array(goal['values'])
                def error(mat):
                    delta=np.abs(mat[slot-1,o:o+len(target)]-target)
                    return round(float(np.rad2deg(delta).max()if len(target)>1 else delta[0]),4)
                rec['targets'].append(dict(role=goal['role'],slot=slot,guided_error=error(q)))
            out.append(rec)
            break
summary={}
for row in out:
    for target in row['targets']:
        key='%d-%s'%(row['success'],target['role'])
        summary.setdefault(key,[]).append(target['guided_error'])
summary={k:dict(count=len(v),median=float(np.median(v)),minimum=min(v),maximum=max(v))for k,v in summary.items()}
(Z/'repair180_first.json').write_text(json.dumps(dict(data=out,summary=summary)))
print(summary)
