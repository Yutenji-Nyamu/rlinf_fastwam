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


if __name__=='__main__':
    live() if sys.argv[1:]==['--live'] else main()
