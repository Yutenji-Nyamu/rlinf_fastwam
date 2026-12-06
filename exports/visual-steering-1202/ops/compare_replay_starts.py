"""Compare the two resets already recorded for the same recovery scene."""
import json
import random
import sys
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parents[1]
ROOT=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50/natural-rollouts')


def main():
    sys.path[:0]=[str(BASE/'inference'),str(BASE/'rpent')]
    from behavior_recovery_smoke import replay_starts_at_reference
    trials=sorted(ROOT.glob('*/seed-*/recovery-0[1-3]/initial.npz'))
    random.Random(100062).shuffle(trials)
    rows=[];tasks={}
    for initial in trials:
        run=initial.parent
        task=run.parent.parent.name
        if tasks.get(task,0)>=3:continue
        policy=run.parent/'policy/native_steps/policy/step-000000.npz'
        replay=run/'native_steps/prefix_replay/step-000000.npz'
        if not replay.exists() or not policy.exists():continue
        with np.load(initial) as before,np.load(replay) as after,np.load(policy) as original:
            keys=('head','left_wrist','right_wrist','qpos_target14')
            if not all(key in before and key in after and key in original for key in keys):continue
            rows.append(dict(task=task,seed=run.parent.name,attempt=run.name,
                initial_matches_second=all(np.array_equal(before[key],after[key]) for key in keys),
                initial_matches_original=all(np.array_equal(before[key],original[key]) for key in keys),
                second_matches_original=all(np.array_equal(after[key],original[key]) for key in keys)))
        status=json.loads((run/'initial.json').read_bytes())['episode_status']
        assert replay_starts_at_reference(run, run.parent/'policy', status)==rows[-1]['initial_matches_original']
        assert not replay_starts_at_reference(run, run.parent/'policy', {**status,'take_action_cnt':1})
        tasks[task]=tasks.get(task,0)+1
        if len(rows)>=36:break
    result=dict(n=len(rows),tasks=len(tasks),comparisons=rows)
    (BASE/'results/recovery-reset-equality-1206.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(n=len(rows),tasks=len(tasks),matches={k:sum(row[k] for row in rows)
        for k in ('initial_matches_second','initial_matches_original','second_matches_original')})))


def live():
    receipt=dict(observed=0,reused_first_reset=0,replay_finished=0,matching_prior_replay=0,compared=0,native_success=0)
    for flag in ROOT.glob('*/seed-*/recovery-0[1-3]/prefix-start.json'):
        run=flag.parent
        receipt['observed']+=1
        if not json.loads(flag.read_bytes()).get('reused_first_reset'):continue
        receipt['reused_first_reset']+=1
        if not (run/'ready-for-teacher.json').is_file():continue
        receipt['replay_finished']+=1
        if (run/'receipt.json').is_file() and json.loads((run/'receipt.json').read_bytes()).get('successful_teacher_candidate'):
            receipt['native_success']+=1
        earlier=[p for p in sorted(run.parent.glob('recovery-0[1-3]')) if p.name<run.name and (p/'ready-for-teacher.json').is_file()]
        if earlier:
            receipt['compared']+=1
            with np.load(run/'replay-entry-geometry.npz') as a,np.load(earlier[-1]/'replay-entry-geometry.npz') as b:
                receipt['matching_prior_replay']+=all(np.array_equal(a[key],b[key]) for key in ('head','qpos_target14','left_tcp_pose','right_tcp_pose'))
    (BASE/'results/recovery-reset-live-1206.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt))


def compare_stamp_approach():
    case=ROOT/'stamp_seal/seed-100049'
    old,new=(case/f'recheck-{kind}-1206' for kind in ('official-pregrasp','upstream-pregrasp'))
    a,b=(run/'replay-entry-geometry.npz' for run in (old,new))
    with np.load(a,allow_pickle=False) as left,np.load(b,allow_pickle=False) as right:
        entry_equal={k:np.array_equal(left[k],right[k]) for k in ('head','qpos_target14','left_tcp_pose','right_tcp_pose')}
    old_steps,new_steps=(run/'native_steps/teacher' for run in (old,new))
    old_rows,new_rows=([json.loads(line) for line in (folder/'steps.jsonl').read_text().splitlines()] for folder in (old_steps,new_steps))
    sampled=[]
    for index in sorted({0,len(old_rows)//2,len(old_rows)-1}):
        if not 0<=index<len(new_rows):continue
        with np.load(old_steps/old_rows[index]['arrays'],allow_pickle=False) as left,np.load(new_steps/new_rows[index]['arrays'],allow_pickle=False) as right:
            pose=lambda sample:json.loads(sample['scene_points_json'].tobytes())['seal']['pose_wxyz']
            sampled.append(dict(action_index=index,action_equal=np.array_equal(left['action14'],right['action14']),
                                state_equal=np.array_equal(left['qpos_target14'],right['qpos_target14']),
                                seal_pose_equal=np.array_equal(pose(left),pose(right))))
    result=dict(task='stamp_seal',seed=100049,prefix=64,entry_equal=entry_equal,sampled_before_first_rejected_motion=sampled)
    (BASE/'results/stamp-matched-approach-1206.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))


if __name__=='__main__':
    if sys.argv[1:]==['--live']:live()
    elif sys.argv[1:]==['--compare-stamp']:compare_stamp_approach()
    else:main()
