"""Summarize matched case diagnostics, measured credits, physical outcomes and a real recovery strip."""
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from pathlib import Path
from statistics import mean
import json
import sys

import numpy as np
from PIL import Image
from size_dev_recovery import read, save
from size_runtime import OUT


def models(root):
    source=read(root/'report.json')
    rows=defaultdict(list)
    unsupported=[]
    executions={}
    for row in source['rows']:
        if row.get('unavailable'):
            unsupported.append(row['model'])
            continue
        plan=row['proposal']
        seed=row['seed']
        key='-'.join(map(str,(seed,plan['block'],plan['arm'],plan['contact_id'],int(plan['use_seeded_slots']))))
        if plan['retry']:
            result=read(root/'physical'/key/'result.json')
            if not result['physical']:
                raise ValueError(f'Missing physical outcome for {key}')
            executions[key]=result['success']
        else:
            key=None
        rows[row['actual_model'],row['actual_effort']].append(dict(seed=seed,physical_key=key,
            success=bool(executions.get(key)),standard_credits=row['standard_credits'],tokens=row['tokens'],seconds=row['seconds']))
    return dict(cases=source['cases'],tested=[dict(model=k[0],effort=k[1],trials=v,
            mean_credits=round(mean(r['standard_credits'] for r in v),4),mean_seconds=round(mean(r['seconds'] for r in v),1),
            native_success=sum(r['success'] for r in v),declined=sum(r['physical_key'] is None for r in v)) for k,v in rows.items()],
            standard_credits=round(sum(r['standard_credits'] for v in rows.values() for r in v),5),physical_replays=executions,
            unavailable=unsupported,standard_rates=source['standard_rates'])


def physics(root):
    result={}
    for label in ('original-v2','cube-faces-v3','cleared-hands-v4','recorded-hold-v3.1','remaining-lift','carried-translation','free-yaw-placement','selected-model'):
        cases={}
        for f in sorted((root/label).glob('*/result.json')):
            item=read(f)
            replay=read(f.parent/'replay.json')
            rows=f.parent/'native_steps/teacher/steps.jsonl'
            correction=sum(1 for _ in rows.open('rb')) if rows.is_file() else 0
            cases[f.parent.name]=dict(prefix=item['entry']['prefix'],native_success=item['native_success'],
                stored_actions=correction,drift_mm=round(replay['max_block_drift_m']*1000,3),
                actual_seconds=item['seconds'],reason=item.get('reason','')[:170],packed=(f.parent/'admitted.json').exists())
        result[label]=cases
    return result


def pictures(root):
    import json
    folder=root/'cube-faces-v3/A-384073/native_steps/teacher'
    steps=[json.loads(line) for line in (folder/'steps.jsonl').read_bytes().splitlines()]
    mid=next((s for s in steps if s['stage']=='place_actor'),steps[len(steps)//2])
    frames=[]
    for row in (steps[0],mid,steps[-1]):
        with np.load(folder/row['arrays'],allow_pickle=False) as data:
            frames.append(Image.fromarray(data['head']).convert('RGB'))
    frames.insert(1,Image.open(root/'original-v2/A-384073/case-review.png').convert('RGB'))
    for i,im in enumerate(frames):
        im.save(OUT/f'size-recovery-384073-view-{i}.jpg',quality=86)
    return [steps[0]['before_action_count'], None, mid['before_action_count'], steps[-1]['before_action_count']]


def reachable_staging(root):
    trial=root/'reachable-staging-v1/A-384065'
    native=read(trial/'native-success.json')
    admitted=read(trial/'admitted.json')
    replay=read(trial/'replay.json')
    steps=trial/'native_steps/teacher'
    trace=[json.loads(line) for line in (steps/'steps.jsonl').read_bytes().splitlines()]
    if not native["native_success"] or not admitted["native_success"]:
        raise ValueError("The staging example requires the admitted native recovery")
    stages=[]
    for i,row in enumerate(trace):
        key=[row['arm'],row['block'],row['stage']]
        if not stages or key!=stages[-1]['stage']:
            stages.append(dict(stage=key,first=i,count=0))
        stages[-1]['count']+=1
    temporary=next(s for s in stages if s['stage']==['right','middle','place_actor'])
    large=next(s for s in stages if s['stage']==['left','large','place_actor'])
    indices=[0,temporary['first']+temporary['count']-1,large['first']+large['count']-1,len(trace)-1]
    frames=[]
    for i in indices:
        with np.load(steps/trace[i]['arrays'],allow_pickle=False) as raw:
            frames.append(Image.fromarray(raw['head']).convert('RGB'))
    w,h=frames[0].size
    strip=Image.new('RGB',(4*w+12,h),'white')
    for j,im in enumerate(frames):
        strip.paste(im,(j*(w+4),0))
    strip.save(OUT/'size-384065-recovery.jpg',quality=89)
    record=dict(seed=native['seed'],prefix=native['prefix'],actual_corrections=len(trace),
                native_success=native['native_success'],packed=bool(admitted['native_success']),
                max_block_drift_m=replay['max_block_drift_m'],max_qpos_error=replay['max_qpos_error'],
                stages=stages,view_frames=[trace[i]['before_action_count'] for i in indices])
    save(OUT/'size-384065-recovery.json',record)
    print(json.dumps(record))


if __name__=='__main__' and sys.argv[1:]==['--reachable-staging']:
    reachable_staging(OUT/'teacher-comparison-1208')
elif __name__=='__main__':
    folder=OUT/'teacher-comparison-1208'
    feasible={}
    for f in folder.glob('feasibility-*.json'):
        row=read(f)
        feasible[row['seed']]=[dict(step=s['step'],cube=s['xyz'],drift_mm=s['cube_drift_mm'],
             candidates={arm:{origin:info['counts'].get('planned_poses',0) for origin,info in arms.items()}
                         for arm,arms in s['arms'].items()}) for s in row['records']]
    statuses=folder/'planner-verdict/A-384065/planner-status.json'
    live=OUT/'model-comparison-1208/selected-route.json'
    report=dict(time=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
        models=models(OUT/'model-comparison-1208'),physics=physics(folder),grasp_feasibility=feasible,
        visual_steps=pictures(folder),placement_planner_384065=read(statuses) if statuses.is_file() else [],
        held_case_model_trials=read(live) if live.is_file() else [],
        base_pool_counts=read(OUT/'feedback/base/progress.json')['pool_counts'])
    save(OUT/'recovery-model-evidence.json',report)
    print(report['time'],report['base_pool_counts'],report['models']['standard_credits'],flush=True)
