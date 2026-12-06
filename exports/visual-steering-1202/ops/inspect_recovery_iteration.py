"""Compare actual mug and peg positions and distinguish finished repairs from interrupted ones."""
from collections import Counter, deque
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from profile_recovery_stages import BASE, ROOT, worker_processes
from audit_recovery_causes import recorded_outcome


def read(path):
    return json.loads(path.read_bytes()) if path.is_file() else {}


def geometry(path):
    with np.load(path,allow_pickle=False) as data:
        actors=json.loads(data['scene_points_json'].tobytes())
        mug=actors['mug']
        rack=actors['rack']
        h=np.asarray(mug['points']['functional:0'])
        rack_center=np.array(rack['pose_wxyz'][:3])
        rack_tip=np.array(rack['points']['functional:0'])
        target=(rack_center+rack_tip)/2
        return dict(xy_error_mm=(1000*(target[:2]-h[:2])).round(3).tolist(),
                    handle_height_mm=round(1000*h[2],3),mug_xyz_mm=(1000*np.array(mug['pose_wxyz'][:3])).round(3).tolist(),
                    right_grip=float(data['right_gripper']),left_grip=float(data['left_gripper']),
                    tcp_distance_mm={arm:round(1000*float(np.linalg.norm(np.asarray(data[arm+'_tcp_pose'])[:3]-mug['pose_wxyz'][:3])),1)
                                     for arm in ('left','right')})


def wall_limit_cases(active,measure_alignment=False):
    """Classify missing results by the last native write, across the whole queue."""
    limit=read(BASE/'collection-queue.json')['recovery_timeout_seconds']
    counts=Counter()
    seeds=set()
    per_task=Counter()
    alignments=[]
    measured=Counter()
    unavailable=Counter()
    for program in ROOT.glob('*/seed-*/recovery-0[1-3]/teacher_program.executed.json'):
        run=program.parent
        if run in active or (run/'receipt.json').exists() or (run/'error.json').exists():
            continue
        counts['issued_without_result']+=1
        actions=run/'native_steps/teacher/steps.jsonl'
        if not actions.is_file() or not actions.stat().st_size:
            continue
        counts['with_motion']+=1
        elapsed=actions.stat().st_mtime-(run/'run.json').stat().st_mtime
        if abs(elapsed-limit)<=10:
            counts['with_motion_near_old_wall_limit']+=1
            seeds.add(run.parent)
            per_task[run.parent.parent.name]+=1
            task=run.parent.parent.name
            if measure_alignment and task in ('stamp_seal','hanging_mug','handover_block'):
                final=recorded_outcome(run)
                if task=='stamp_seal' and 'stamp_xy_error_cm' in final:
                    inside=max(final['stamp_xy_error_cm'])<1
                elif task=='handover_block' and 'handover_xyz_error_mm' in final:
                    x,y,z=final['handover_xyz_error_mm']
                    inside=abs(x)<30 and abs(y)<30 and abs(z)<10
                elif task=='hanging_mug':
                    with actions.open() as stream:
                        last=json.loads(deque(stream,maxlen=1)[0])
                    mug=geometry(actions.parent/last['arrays'])
                    inside=max(map(abs,mug['xy_error_mm']))<20 and mug['handle_height_mm']>860
                else:
                    unavailable[task]+=1
                    continue
                measured[task]+=1
                if inside:
                    case=read(run.parent/'done.json')
                    alignments.append(dict(task=task,seed=case['seed'],attempt=run.name,status=case['status'],
                        actions=final['actions'],after_gripper=final['grippers']))
    result=dict(old_budget_seconds=limit,measurement_tolerance_s=10,counts=dict(counts),
                affected_scenes=len(seeds),by_task=dict(per_task))
    if measure_alignment:result.update(measured=dict(measured),missing_object_measurement=dict(unavailable),
                                       position_aligned_in_last_pre_action=alignments)
    return result


def matched_outcomes():
    rows=[]
    for seed,variant in ((100024,'split-budget'),(100038,'expert-pose'),(100047,'expert-pose')):
        case=ROOT/'hanging_mug'/f'seed-{seed}'
        run=case/f'recheck-{variant}-1206'
        if not run.is_dir():continue
        previous=case/'recovery-03'
        entry='replay-entry-geometry.npz'
        equal={}
        if (run/entry).exists() and (previous/entry).exists():
            with np.load(run/entry,allow_pickle=False) as a,np.load(previous/entry,allow_pickle=False) as b:
                equal={k:np.array_equal(a[k],b[k]) for k in ('head','qpos_target14','left_tcp_pose','right_tcp_pose')}
        row=dict(seed=seed,variant=variant,entry_equal=equal)
        for phase in ('prefix_replay','teacher'):
            stream=run/'native_steps'/phase/'steps.jsonl'
            if stream.is_file():
                with stream.open() as f:row[phase+'_steps']=sum(1 for _ in f)
        for key,name in (('native_goal','native-goal-diagnostic.json'),('budget','corrective-budget.json'),
                         ('timeout','process-timeout.json'),('error','error.json'),('result','teacher-program-result.json')):
            obj=read(run/name)
            if obj and key=='result':
                value=obj.get('return')
                if isinstance(value,dict):row['program_result']={k:value[k] for k in ('stage','stopped','reason') if k in value}
            elif obj:row[key]=obj
        final=read(run/'receipt.json')
        row['native_success']=final.get('successful_teacher_candidate')
        row['duration_seconds']=round((run/'receipt.json').stat().st_mtime-(run/'run.json').stat().st_mtime,1) if final else None
        rows.append(row)
    return rows


def recheck_fallen_entries(refined=False):
    """Check two identified off-table entries with the same selector/model on their original images."""
    plan=read(BASE/'collection-queue.json')
    env={**os.environ,**read(BASE/'inference-environment.json'),'CUDA_VISIBLE_DEVICES':'','PYTHONPATH':str(BASE/'rpent')}
    rollouts=[]
    for seed in ((100022,) if refined else (100022,100035)):
        case=ROOT/'hanging_mug'/f'seed-{seed}'
        path=case/('entry-off-table-refined-1206.json' if refined else 'entry-off-table-recheck-1206.json')
        if not path.is_file():
            subprocess.run([sys.executable,'-Bu',str(BASE/'inference/select_failure_entry.py'),
                '--run',str(case/'policy'),'--task-source',str(Path(plan['source_cache'])/'envs/hanging_mug.py'),
                '--output',str(path)],env=env,cwd=BASE/'rpent',check=True,timeout=290)
        original=read(case/'failure-entry.json')
        updated=read(path)
        heights=dict(updated.get('observed_mug_heights_mm',[]))
        # These measurements are from the actual policy step, before that action.
        def height_at(idx):
            step=case/'policy/native_steps/policy'/f'step-{idx:06d}.npz'
            with np.load(step,allow_pickle=False) as data:
                return round(float(json.loads(data['scene_points_json'].tobytes())['mug']['pose_wxyz'][2])*1000)
        rollouts.append(dict(seed=seed,old_frame=original['prefix_steps'],new_frame=updated['prefix_steps'],
                             old_height_mm=height_at(original['prefix_steps']),new_height_mm=height_at(updated['prefix_steps']),
                             recoverable=updated['recoverable'],model=updated['model_configuration'],
                             observed_fall=bool(heights),failure_mode=updated['failure_mode'],
                             shown_frames=updated.get('observed_frames',[])))
    name='mug-fall-refined-1206.json' if refined else 'mug-fall-entry-1206.json'
    (BASE/'results'/name).write_text(json.dumps(rollouts,indent=2))
    print(json.dumps(rollouts))


def main():
    _workers,active=worker_processes()
    rows=[]
    categories=Counter()
    criteria=Counter()
    for meta in sorted((ROOT/'hanging_mug').glob('seed-*/recovery-0[1-3]/teacher_program.executed.json')):
        run=meta.parent
        receipt=read(run/'receipt.json')
        state='native_result' if receipt else 'exception' if (run/'error.json').is_file() else 'running' if run in active else 'ended_without_receipt'
        categories[state]+=1
        case=run.parent
        entry=read(case/'failure-entry.json')
        teacher=run/'native_steps/teacher'
        records=(teacher/'steps.jsonl').read_bytes().splitlines() if (teacher/'steps.jsonl').is_file() else []
        info=dict(seed=int(case.name.split('-')[-1]),attempt=int(run.name[-2:]),state=state,actions=len(records),
                  prefix=entry.get('prefix_steps'),duration_to_last_write_s=None)
        if (run/'last-rejected-motion.json').is_file():
            rejection=read(run/'last-rejected-motion.json')
            info['rejected_arm']=rejection.get('arm')
            info['plan_status']=rejection.get('plan_status')
        execution=read(run/'teacher-program-result.json').get('return')
        if isinstance(execution,dict):
            for key in ('stopped','reason','error'):
                if isinstance(execution.get(key),str):info['stopped']=execution[key][:140];break
        if records:
            first=teacher/json.loads(records[0])['arrays']
            last=teacher/json.loads(records[-1])['arrays']
            start,end=geometry(first),geometry(last)
            info.update(first=start,last=end,mug_displacement_mm=round(float(np.linalg.norm(np.subtract(end['mug_xyz_mm'],start['mug_xyz_mm']))),1))
            if state=='native_result':
                criteria['measured']+=1
                criteria['off_peg_xy']+=int(max(map(abs,end['xy_error_mm']))>=20)
                criteria['handle_too_low']+=int(end['handle_height_mm']<=860)
                criteria['mug_moved_under_5mm']+=int(info['mug_displacement_mm']<5)
            last_update=last.stat().st_mtime
        else:
            last_update=meta.stat().st_mtime
        info['duration_to_last_write_s']=round(last_update-(run/'run.json').stat().st_mtime,1)
        rows.append(info)
    result=dict(snapshot=datetime.now().astimezone().isoformat(timespec='seconds'),task='hanging_mug',
                categories=dict(categories),finished_moving_candidates=dict(criteria),
                closed_cases=len({r['seed'] for r in rows if r['state']=='native_result'}),
                normalized_goal='Each horizontal axis within 20 mm of the rack midpoint, mug functional point above 860 mm, right jaw open.',
                measurement='Actual native pre-action observations. The final success flag is read from the environment after the action.')
    interrupted=[r['duration_to_last_write_s'] for r in rows if r['state']=='ended_without_receipt' and r['actions']]
    if interrupted:
        result['stopped_without_receipt_seconds']=dict(count=len(interrupted),minimum=min(interrupted),maximum=max(interrupted))
    result['old_time_limit_across_tasks']=wall_limit_cases(active)
    result['matched']=matched_outcomes()
    out=BASE/'results'
    (out/'mug-iteration-1206.json').write_text(json.dumps(result,indent=2))
    (out/'mug-iteration-scenes-1206.json').write_text(json.dumps(rows,indent=2))
    print(json.dumps(result))


if __name__=='__main__':
    if sys.argv[1:]==['--fallen-entries']:recheck_fallen_entries()
    elif sys.argv[1:]==['--fallen-window']:recheck_fallen_entries(refined=True)
    elif sys.argv[1:]==['--triage']:
        result=wall_limit_cases(worker_processes()[1],measure_alignment=True)
        result['snapshot']=datetime.now().astimezone().isoformat(timespec='seconds')
        (BASE/'results/recovery-timeout-triage-1206.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(result))
    else:main()
