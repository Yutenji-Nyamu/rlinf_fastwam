"""Audit executed repairs in a fixed time window against native receipts and recorded state."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import re

import numpy as np

BASE=Path(__file__).resolve().parents[1]
ROOT=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50/natural-rollouts')


def read(path):
    return json.loads(path.read_bytes()) if path.is_file() else {}


def recorded_outcome(run):
    folder=run/'native_steps/teacher'
    manifest=folder/'steps.jsonl'
    if not manifest.is_file():return {'actions':0}
    steps=manifest.read_bytes().splitlines()
    if not steps:return {'actions':0}
    labels=json.loads(steps[-1])
    with np.load(folder/labels['arrays'],allow_pickle=False) as arrays:
        entities=json.loads(arrays['scene_points_json'].tobytes()) if 'scene_points_json' in arrays else {}
        state={arm:float(arrays['after_'+arm+'_gripper']) for arm in ('left','right')}
    poses={k:v['pose_wxyz'][:3] for k,v in entities.items() if 'pose_wxyz' in v}
    result=dict(actions=len(steps),grippers=state,entities=sorted(poses))
    if {'seal','target'}<=poses.keys():
        result['stamp_xy_error_cm']=[round(100*abs(a-b),3) for a,b in zip(poses['seal'][:2],poses['target'][:2])]
    if {'bowl1','bowl2'}<=poses.keys():
        result['bowl_xy_error_cm']=[round(100*abs(a-b),3) for a,b in zip(poses['bowl1'][:2],poses['bowl2'][:2])]
    if run.parent.parent.name=='handover_block':
        box=entities.get('box',{}).get('points',{}).get('functional:0')
        pad=entities.get('target_box',{}).get('points',{}).get('functional:1')
        if box is not None and pad is not None:
            result['handover_xyz_error_mm']=[round(1000*(b-a),3) for a,b in zip(box,pad)]
    return result


def audit(until,hours,tag):
    lower=until-hours*3600
    table=[];stages=defaultdict(Counter);outcomes=defaultdict(Counter)
    for meta in ROOT.glob('*/seed-*/recovery-0[1-3]/teacher_program.executed.json'):
        run=meta.parent
        terminal=next((run/f for f in ('receipt.json','error.json') if (run/f).is_file()),None)
        if terminal is None or not lower<=terminal.stat().st_mtime<=until:continue
        case=run.parent
        task=case.parent.name
        receipt=read(run/'receipt.json')
        selection=read(case/'failure-entry.json')
        payload=read(run/'teacher-program-result.json').get('return')
        printed=json.dumps(payload,ensure_ascii=False) if payload is not None else ''
        feedback=read(case/f"feedback-{int(run.name[-2:]):02d}.json")
        error=read(run/'error.json').get('error','')
        passed=receipt.get('successful_teacher_candidate') is True
        state=recorded_outcome(run)
        planning=bool(re.search(r"""['"](?:stop_reason|plan_status|plan_failed)['"]\s*:\s*(?:['"](?:plan_failed|no_solution|IK Fail|Fail(?:ure)?|IK_FAIL|No Solution)['"]|true\b)""",printed,re.I))
        if passed:outcome='native_success'
        elif error:outcome='program_exception'
        elif not state['actions']:outcome='no_teacher_actions'
        elif planning:outcome='reported_planning_failure'
        else:outcome='acted_goal_unmet'
        outcomes[task][outcome]+=1
        problem_text=error+' '+printed
        row=dict(task=task,seed=int(case.name.split('-')[-1]),attempt=int(run.name[-2:]),passed=passed,
                 evidence=state,outcome=outcome,error=error[:240],planning=planning,entry_prefix=selection.get('prefix_steps'),
                 missing_local_geometry='No such file or directory' in problem_text and 'replay-entry-geometry.npz' in problem_text,
                 result_keys=list(payload) if isinstance(payload,dict) else [],feedback_keys=list(feedback))
        if 'stamp_xy_error_cm' in state:
            position_ok=max(state['stamp_xy_error_cm'])<1
            row['stamp_xy_in_goal_at_last_pre_action']=position_ok
            stages[task]['position_inside' if position_ok else 'position_outside']+=1
        table.append(row)
    only_failed=[r for r in table if not r['passed']]
    seeds={(r['task'],r['seed']) for r in table}
    precise=Counter()
    for row in only_failed:
        if row['task']=='stamp_seal':
            coordinate=row.get('stamp_xy_in_goal_at_last_pre_action')
            if coordinate is not None:precise['xy_aligned' if coordinate else 'xy_misaligned']+=1
            if row['evidence'].get('grippers'):precise['both_grippers_above_0.8' if min(row['evidence']['grippers'].values())>.8 else 'at_least_one_gripper_at_or_below_0.8']+=1
    result=dict(window_end=datetime.fromtimestamp(until).isoformat(timespec='seconds'),hours=hours,
                attempts=len(table),cases=len(seeds),saved_cases=len({(r['task'],r['seed']) for r in table if r['passed']}),
                by_task=outcomes,last_observation=stages,stamp_failed=precise,
                replayed_same_entry_for_multiple_attempts=sum(sum((r['task'],r['seed'])==key for r in table)>1 for key in seeds),
                exception_types=Counter(r['error'].split(':',1)[0] for r in only_failed if r['error']))
    result['task_cases']={t:len({r['seed'] for r in table if r['task']==t}) for t in outcomes}
    result['missing_local_geometry_including_caught_exceptions']=sum(r['missing_local_geometry'] for r in only_failed)
    handover=Counter()
    for r in only_failed:
        delta=r['evidence'].get('handover_xyz_error_mm')
        if delta is None:continue
        handover['measured']+=1
        handover['xy_outside_30mm_before_last_action']+=int(any(abs(v)>=30 for v in delta[:2]))
        handover['z_outside_10mm_before_last_action']+=int(abs(delta[2])>=10)
        handover['right_gripper_still_closed_after_last_action']+=int(r['evidence']['grippers']['right']<=.8)
    result['handover_failed']=handover
    results=BASE/'results';(results/f'recovery-cause-details-{tag}.json').write_text(json.dumps(table,indent=2))
    (results/f'recovery-causes-{tag}.json').write_text(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--until',required=True)
    parser.add_argument('--hours',default=2,type=float)
    parser.add_argument('--tag',choices=['1206','queue-1206'],default='1206')
    args=parser.parse_args()
    print(json.dumps(audit(datetime.fromisoformat(args.until).timestamp(),args.hours,args.tag)))
