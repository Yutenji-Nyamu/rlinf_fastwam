"""Run a saved teacher that stopped on the previous native result format, at its original intervention."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time

from natural_failure_pipeline import BASE, execute, read, recovery_infrastructure_error, write


DATA_ERROR = "AttributeError: 'dict' object has no attribute 'data'"


def saved_attempt(case):
    for run in sorted(case.glob('recovery-0[1-3]'), reverse=True):
        error = run / 'error.json'
        if (error.is_file() and read(error).get('error') == DATA_ERROR
                and (run / 'teacher_program.executed.py').is_file()
                and (run / 'teacher_program.executed.json').is_file()
                and read(run/'teacher_program.executed.json').get('native_teacher_interface') != 'mapping-data-v1'):
            return run
    return None


def replay(case, plan, gpu):
    """Caller holds the existing per-scene lock. All image/action recording uses the normal driver."""
    row = read(case/'done.json')
    source = saved_attempt(case)
    if row['status'] != 'natural_failure' or source is None:
        return None
    policy = case/'policy'
    original = read(policy/'collection.json')['policy_status']
    entry = read(source/'ready-for-teacher.json')['episode_status']
    if original.get('eval_success') is not False or entry.get('eval_success') is not False:
        raise ValueError('Expected the original failed rollout and a pre-success intervention')
    dest = case/('recheck-interface-v1-'+source.name)
    entry_length = entry['take_action_cnt']
    if dest.is_dir() and not (dest/'teacher_program.executed.py').is_file() and recovery_infrastructure_error(dest):
        dest.rename(case/f'{dest.name}-setup-{time.time_ns()}')
    if not dest.exists():
        template = read(BASE/'inference/agent_monitor_smoke_argv.json')
        command = [sys.executable,'-Bu',str(BASE/'inference/behavior_recovery_smoke.py')]
        for option in ('--vla-backend','--pi05-python','--pi05-rlinf-repo','--vla-model-path','--task-config'):
            command.extend([option,template[template.index(option)+1]])
        command += ['--task-name',row['task'],'--seed',str(row['seed']),'--cuda-device',str(gpu),
                    '--request-json',str(policy/'request.json'),'--replay-source-run',str(policy),
                    '--replay-prefix-steps',str(entry_length),'--teacher-script',str(source/'teacher_program.executed.py'),
                    '--output-dir',str(dest),'--max-episode-steps',str(plan['teacher_collection_step_limit'])]
        env = {**os.environ,**read(BASE/'inference-environment.json'),'CUDA_VISIBLE_DEVICES':str(gpu),
               'RPENT_VISUAL_STAGE_TOOLS':'1','RPENT_SHARED_POLICY':'1','RPENT_CAPTURE_TIMING':'1',
               'RPENT_CAPTURE_CAMERAS':plan.get('capture_cameras','policy3'),'RPENT_RAY_SPP':str(plan.get('ray_spp',32)),
               'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PYTHONPATH':str(BASE/'rpent')}
        execute(command,case/(dest.name+'.log'),plan['recovery_timeout_seconds'],
                cwd=BASE/'rpent',env=env,corrective_run=dest)
    receipt = read(dest/'receipt.json') if (dest/'receipt.json').is_file() else {}
    sent = dest/'teacher_program.executed.py'
    if not sent.is_file():
        return dict(task=row['task'],seed=row['seed'],status='no_saved_program_executed',
                    setup_error=recovery_infrastructure_error(dest))
    if sent.read_bytes() != (source/sent.name).read_bytes():
        raise ValueError('The replayed program differs from the saved one')
    path = dest/'native_steps/teacher/steps.jsonl'
    actions = sum(1 for _ in path.open()) if path.is_file() else 0
    success = receipt.get('successful_teacher_candidate') is True
    result = dict(task=row['task'],seed=row['seed'],source_attempt=source.name,prefix=entry_length,
                  identical_program=True,model_calls=0,actions=actions,native_success=success,
                  status='native_terminal' if receipt else 'program_error' if (dest/'error.json').is_file() else 'interrupted')
    if (dest/'error.json').is_file():
        result['error'] = read(dest/'error.json')['error']
    if not receipt and (dest/'process-timeout.json').is_file():
        result['status'] = 'wall_timeout'
        result['timeout'] = read(dest/'process-timeout.json')
    write(dest/'interface-replay.json',result)
    if success:
        row.update(status='recovered',recovery_deferred=False,recovery_run=str(dest),time=time.time(),
                   training_segments=[dict(run=str(dest),phases=['prefix_replay','teacher'])])
        write(case/'done.json',row)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',required=True)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--gpu',type=int,choices=(5,6),required=True)
    args = parser.parse_args()
    plan = read(BASE/'collection-queue.json')
    if not any((i['task'],i['seed'])==(args.task,args.seed) for i in plan['episodes']):
        raise ValueError('Scene is absent from the collection plan')
    case = Path(plan['output'])/args.task/f'seed-{args.seed}'
    with (case/'recovery-worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        print(json.dumps(replay(case,plan,args.gpu)),flush=True)
