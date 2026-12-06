"""Recover an observed native terminal or requeue one frozen program on the normal GPU wave."""
import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path
import sys
import time

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE/'inference'))
from natural_failure_pipeline import read, write
from teacher_interface_replay import saved_attempt


def retained_from_raw(case, run, row):
    original = read(case/'policy/collection.json')
    entry = read(run/'ready-for-teacher.json')['episode_status']
    if (original['policy_status'].get('eval_success') is not False or entry.get('eval_success') is not False
            or entry.get('actual_seed') != row['seed'] or (run/'controlled-perturbation.json').exists()):
        return None
    count = 0
    parts = {}
    last = {}
    for phase in ('prefix_replay', 'teacher'):
        folder = run/'native_steps'/phase
        records = folder/'steps.jsonl'
        parts[phase] = 0
        if not records.is_file():
            continue
        with records.open() as stream:
            for line in stream:
                step = json.loads(line)
                if (step['before_action_count'] != count or step['phase'] != phase
                        or step['episode_status'].get('actual_seed') != row['seed']
                        or step['episode_status']['take_action_cnt'] != count + 1
                        or not (folder/step['arrays']).is_file()):
                    raise ValueError(f'Inconsistent physical step {phase} {count} in {run}')
                count += 1
                parts[phase] += 1
                last = step['episode_status']
    if (parts['prefix_replay'] != entry['take_action_cnt'] or parts['teacher'] == 0
            or last.get('eval_success') is not True):
        return None
    return dict(policy_status=original['policy_status'],policy_status_source='reference_completed_rollout',
                policy_actions=0,reference_policy_actions=original['policy_actions'],
                replayed_policy_actions=parts['prefix_replay'],teacher_executed=True,controlled_perturbation=False,
                replay_prefix_steps=parts['prefix_replay'],final_status={**last,'policy_actions':0,'native_actions':parts['teacher']},
                has_corrective_action=True,successful_teacher_candidate=True,native_steps=str(run/'native_steps'),
                receipt_source='original_recorded_post_action_status',observed_prefix=parts['prefix_replay'],
                observed_corrections=parts['teacher'],preserved_program_error=read(run/'error.json')['error'])


def reconcile(apply, wait_owned=False):
    root=Path(read(BASE/'collection-queue.json')['output'])
    inventory=read(BASE/'results/teacher-contract-cases.json')
    scenes={(r['task'],r['seed']) for r in inventory['rows']}
    counts=Counter()
    cases=[]
    for task,seed in sorted(scenes):
        case=root/task/f'seed-{seed}'
        with (case/'recovery-worker.lock').open('a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX if wait_owned else fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                counts['currently_owned']+=1
                continue
            row=read(case/'done.json')
            if row['status'] != 'natural_failure':
                counts[row['status']]+=1
                continue
            source=saved_attempt(case)
            if source is None:
                continue
            if ((row.get('interface_replay') and not row['interface_replay'].get('setup_error'))
                    or (case/('recheck-interface-v1-'+source.name)/'interface-replay.json').is_file()):
                counts['replay_already_processed']+=1
                continue
            receipt=None
            proven=next((r for r in inventory['rows'] if r['task']==task and r['seed']==seed
                         and r['last_native_goal'] is True), None)
            if proven:
                source=case/proven['attempt']
                receipt=retained_from_raw(case,source,row)
                if receipt is None:
                    raise ValueError(f'Incomplete terminal evidence in {source}')
            if receipt:
                outcome='original_native_success'
                if apply:
                    path=source/'receipt.json'
                    if path.is_file() and read(path) != receipt:
                        raise ValueError(f'Conflicting existing receipt at {path}')
                    write(path,receipt)
                    row.update(status='recovered',recovery_deferred=False,time=time.time(),recovery_run=str(source),
                               training_segments=[dict(run=str(source),phases=['prefix_replay','teacher'])],
                               recovered_from='recorded_native_terminal_after_program_error')
                    write(case/'done.json',row)
            else:
                outcome='already_scheduled' if row.get('recovery_deferred') else 'requeued_frozen_program'
                if apply and not row.get('recovery_deferred'):
                    row.update(recovery_deferred=True,recovery_outcome='teacher_interface_replay_pending')
                    write(case/'done.json',row)
            counts[outcome]+=1
            cases.append(dict(task=task,seed=seed,source=source.name,outcome=outcome,
                              prefix=receipt['observed_prefix'] if receipt else None,
                              corrections=receipt['observed_corrections'] if receipt else None))
    report=dict(apply=apply,time=time.strftime('%Y-%m-%d %H:%M:%S %z'),counts=counts,cases=cases)
    if apply:
        name='teacher-contract-reconciliation-drained.json' if wait_owned else 'teacher-contract-reconciliation.json'
        write(BASE/'results'/name,report)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply',action='store_true')
    parser.add_argument('--wait-owned',action='store_true',help='Wait for existing scene workers to release their lock.')
    args=parser.parse_args()
    print(json.dumps(reconcile(args.apply,args.wait_owned)['counts']))
