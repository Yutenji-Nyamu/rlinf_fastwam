"""Attribute changes to scheduling vs learning. No changes to the evaluation process."""
from pathlib import Path
import json
import numpy as np
from size_runtime import EVALUATION

base=Path(__file__).resolve().parents[1]
q=base/'size-ranking-1207/cabinet-priority'
ctrl=q/'controlled-73'
job=q/'iteration75/placement75'
def read(p):return json.loads(p.read_bytes())
def folder(tag):
    return EVALUATION/f'cabinet-{tag}-cabinet-train-origin192-v1/formal/A'
def trace(f):
    with np.load(f/'scorer.npz')as x:return x['step_xyz_tcp_grip_qpos']
def tally():
    reference=folder('placement75-route-only-44500')
    records={p.parent.name:read(p)for p in reference.glob('seed-*/result.json')}
    assert len(records)==192
    wins={x['seed']for x in records.values()if x['native_success']}
    first=set(read(ctrl/'recenter-44500.json')['wins'])
    seeds=set(read(base/'public/cabinet-train-origin192-v1.json')['seeds'])
    assert seeds=={x['seed']for x in records.values()}
    changes={}
    for chosen in sorted(job.glob('seed-*/chosen.json')):
        record=read(chosen)
        src=read(chosen.parent/record['directory']/'success.json')
        seed=record['seed'];cut=record['cut']
        a=reference/f'seed-{seed}'
        b=folder(src['options']['arm'])/f'seed-{seed}'
        current=trace(a);prior=trace(b)
        switch=read(a/'slot-events.json')['events'][-1]
        assert src['native_success']and switch['step']==cut and src['trigger']==[cut,switch['kind']]
        before=float(np.max(abs(current[:cut]-prior[:cut])))
        assert before<1e-5
        delta=np.abs(current[:,1:3]-current[:,4:6])*100
        changes[seed]=dict(step=cut,kind=switch['kind'],prefix_error=before,native=seed in wins,
             teacher_actions=record['stop']-cut,episode_steps=len(current),offset_at_entry=delta[cut-1].tolist(),
             offset_after50=delta[min(cut+49,len(current)-1)].tolist())
    assert len(changes)==7
    follow={}
    for p in sorted(job.glob('*.json')):
        x=read(p)
        if not isinstance(x,dict) or not all(f in x for f in ('step','gained','lost','success')):continue
        tag='placement75-'+p.stem+'-'+x['step'].removeprefix('global_step_')
        rows=[read(f)for f in folder(tag).glob('seed-*/result.json')]
        assert len(rows)==192 and {r['seed']for r in rows}==seeds
        score={r['seed']for r in rows if r['native_success']}
        assert len(score)==x['success']
        follow[tag]=dict(success=len(score),new_vs_route=sorted(score-wins),loss_vs_route=sorted(wins-score),
             new_outside7=sorted(score-wins-changes.keys()),lost_outside7=sorted(wins-score-changes.keys()))
    return dict(old=len(first),new=len(wins),wins=sorted(wins-first),losses=sorted(first-wins),new_seeds=changes,follow=follow)

if __name__=='__main__':
    report=tally()
    (ctrl/'decisions77.json').write_text(json.dumps(report,indent=2))
    print(report)
