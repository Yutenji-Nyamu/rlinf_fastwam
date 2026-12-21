"""Pair direct N1 and original N10 by seed, input and equivalent noise for the first block."""
from pathlib import Path
import json
import numpy as np

def first(g,sel):
    def get(root):
        spec=json.loads((root/'candidates.json').read_bytes())
        label,=[s['label'] for s in spec if s['step']==50000 and s['mode']=='ae']
        return root/'rollouts'/label/'formal/A'
    old=get(g/'raw-selection')
    new=get(sel)
    items=[]
    for f in sorted(new.glob('seed-*/input-0000.npz')):
        qa,qb=old/f.parent.name,new/f.parent.name
        if not (qb/'chunks.jsonl').exists():continue
        def read1(q):
            lines=(q/'chunks.jsonl').read_bytes().splitlines()
            if not lines:return {}
            c=json.loads(lines[0])
            return [c['noise_seed'],c['instruction'],c['start']]
        if not read1(qb):continue
        assert read1(qa)==read1(qb)
        with np.load(qa/f.name)as a,np.load(f)as b:
            if not all(np.array_equal(a[k],b[k]) for k in ['model_head','wrists','state']):
                raise ValueError('Different starting observation: '+qa.name)
            diff=b['actions']-a['actions']
            assert diff.shape==(50,14)
            grip=abs(diff[:,[6,13]])
            angles=np.rad2deg(abs(np.delete(diff,[6,13],axis=1)))
            items.append([int(qb.name[5:]),float(angles.mean()),float(angles.max()),
                          float(np.rad2deg(abs(diff[:,5])).max()),float(grip.max())])
    arr=np.array(items)
    scores={}
    for v in items:
        k=v[0]
        a,b=(json.loads((r/f'seed-{k}/result.json').read_bytes())['native_success']for r in (old,new))
        scores[k]=('won' if b else 'lost') if a!=b else ('both_ok' if b else 'both_failed')
    strata={}
    for label in sorted(set(scores.values())):
        part=np.asarray([v for v in items if scores[v[0]]==label])
        strata[label]=dict(n=len(part),median=np.median(part[:,1:],axis=0).round(5).tolist(),
                           max_angle_deg=round(float(part[:,2].max()),4),
                           left_wrist_over30=sorted(int(v[0])for v in part if v[3]>30))
    return dict(rows=len(items),paired=strata,cols=['mean_abs_degree','max_abs_degree','max_left_q6_degree','max_jaw'],
                median=np.median(arr[:,1:],axis=0).round(5).tolist(),
                p90=np.percentile(arr[:,1:],90,axis=0).round(5).tolist(),
                worst=sorted(items,key=lambda v:-v[2])[:6],over30=[v[0]for v in items if v[2]>30])
if __name__=='__main__':
    import sys
    print(json.dumps(first(Path(sys.argv[1]),Path(sys.argv[2]))))
