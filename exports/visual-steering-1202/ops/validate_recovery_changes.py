"""Replay two previously closed native failures with the same intervention state."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import sys
import time
from collections import Counter

BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/'inference'))
from natural_failure_pipeline import execute,read,write


def report(plan):
    """Separate new program inputs, finished native executions and verified successes."""
    root=Path(plan['output'])
    counts=Counter()
    tasks=Counter()
    for program in root.glob('*/seed-*/recovery-0[1-3]/teacher.json'):
        try:meta=read(program)
        except (FileNotFoundError,json.JSONDecodeError):continue
        evidence=meta.get('execution_evidence',{})
        if evidence.get('version')!='replay-and-outcome-v1':continue
        run=program.parent
        counts['generated']+=1
        tasks[run.parent.parent.name]+=1
        for key in ('selected_failure','previous_end_image','last_rejected_motion'):
            counts[key]+=int(bool(evidence.get(key)))
        counts['started']+=int((run/'teacher_program.executed.py').is_file())
        receipt=read(run/'receipt.json') if (run/'receipt.json').is_file() else {}
        counts['finished']+=int(bool(receipt) or (run/'error.json').is_file())
        counts['native_success']+=int(receipt.get('successful_teacher_candidate') is True)
        counts['native_goal_diagnostics']+=int((run/'native-goal-diagnostic.json').is_file())
        counts['used_alternate_poses']+=int((run/'motion-options.json').is_file())
    matched=[]
    for task,seed in (('stamp_seal',100017),('stamp_seal',100049),('handover_block',100006)):
        case=root/task/f'seed-{seed}'
        dest=case/'recheck-context-1206'
        if not dest.is_dir():continue
        receipt=read(dest/'receipt.json') if (dest/'receipt.json').is_file() else {}
        selection=case/('entry-recheck-1206.json' if task=='handover_block' else 'failure-entry.json')
        state=dict(task=task,seed=seed,selected_prefix=read(selection)['prefix_steps'],
                   replayed=sum(1 for _ in (dest/'native_steps/prefix_replay').glob('step-*.npz')),
                   actions=sum(1 for _ in (dest/'native_steps/teacher').glob('step-*.npz')),
                   end_image=(dest/'final-head.png').exists(),finished=bool(receipt) or (dest/'error.json').exists(),
                   native_success=receipt.get('successful_teacher_candidate') is True)
        if (dest/'error.json').is_file():state['error_type']=read(dest/'error.json')['error'].split(':',1)[0]
        if (dest/'teacher.json').is_file():state['evidence']=read(dest/'teacher.json').get('execution_evidence',{})
        if (dest/'last-rejected-motion.json').is_file():state['rejected_motion']=True
        if (dest/'teacher-goal-readings.json').is_file():state['teacher_placement_reads']=len(read(dest/'teacher-goal-readings.json'))
        if (dest/'native-goal-diagnostic.json').is_file():state['final_measurement']=read(dest/'native-goal-diagnostic.json')
        matched.append(state)
    result=dict(snapshot=time.strftime('%Y-%m-%d %H:%M:%S %z'),new_programs=counts,tasks=tasks,matched=matched)
    write(BASE/'results/recovery-fix-live-1206.json',result)
    print(json.dumps(result))


def reselect(plan):
    case=Path(plan['output'])/'handover_block/seed-100006'
    original=read(case/'failure-entry.json')
    out=case/'entry-recheck-1206.json'
    if not out.exists():
        argv=[sys.executable,'-Bu',str(BASE/'inference/select_failure_entry.py'),
              '--run',str(case/'policy'),'--task-source',str(Path(plan['source_cache'])/'envs/handover_block.py'),
              '--output',str(out)]
        env={**os.environ,**read(BASE/'inference-environment.json'),'CUDA_VISIBLE_DEVICES':'','PYTHONPATH':str(BASE/'rpent')}
        if execute(argv,case/'entry-recheck-1206.log',280,cwd=BASE/'rpent',env=env):
            raise RuntimeError('Selection failed; see the per-seed log')
    after=read(out)
    result=dict(task='handover_block',seed=100006,old_prefix=original['prefix_steps'],new_prefix=after['prefix_steps'],
                observed=after['prefix_steps'] in after['observed_frames'],recoverable=after['recoverable'],model=after['model_configuration'])
    write(BASE/'results/recovery-entry-recheck-1206.json',result)
    print(json.dumps(result))


def recheck(plan,seed,gpu,reuse,task='stamp_seal',alternate=False):
    case=Path(plan['output'])/task/f'seed-{seed}'
    dest=case/'recheck-context-1206'
    with (case/'recovery-worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        row=read(case/'done.json')
        if row['status']!='natural_failure' or row.get('recovery_deferred'):
            return dict(seed=seed,status=row['status'],skipped=True)
        entry_path=case/('entry-recheck-1206.json' if alternate else 'failure-entry.json')
        entry=read(entry_path)
        policy=case/'policy'
        template=read(BASE/'inference/agent_monitor_smoke_argv.json')
        argv=[sys.executable,'-Bu',str(BASE/'inference/behavior_recovery_smoke.py')]
        for key in ('--vla-backend','--pi05-python','--pi05-rlinf-repo','--vla-model-path','--task-config'):
            argv.extend([key,template[template.index(key)+1]])
        teacher=case/'recovery-01/teacher.py' if reuse else dest/'teacher.py'
        argv.extend(['--task-name',task,'--seed',str(seed),'--cuda-device',str(gpu),
            '--output-dir',str(dest),'--request-json',str(policy/'request.json'),
            '--replay-source-run',str(policy),'--replay-prefix-steps',str(entry['prefix_steps']),
            '--teacher-script',str(teacher),'--teacher-wait-seconds',str(plan.get('teacher_generation_timeout_seconds',600)),
            '--max-episode-steps',str(plan['teacher_collection_step_limit'])])
        if not reuse:
            argv.extend(['--teacher-task-source',str(Path(plan['source_cache'])/'envs'/f'{task}.py')])
            if alternate:argv+=['--teacher-failure-entry',str(entry_path)]
            else:argv+=['--teacher-feedback',str(case/'feedback-01.json')]
        env={**os.environ,**read(BASE/'inference-environment.json'),'CUDA_VISIBLE_DEVICES':str(gpu),
             'RPENT_TEACHER_MODEL_ROLE':'recovery','RPENT_VISUAL_STAGE_TOOLS':'1','RPENT_SHARED_POLICY':'1',
             'RPENT_CAPTURE_TIMING':'1','RPENT_CAPTURE_CAMERAS':plan.get('capture_cameras','policy3'),
             'RPENT_RAY_SPP':str(plan.get('ray_spp',32)),'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
             'PYTHONPATH':str(BASE/'rpent')}
        if not dest.is_dir():
            execute(argv,case/'recheck-context-1206.log',plan['recovery_timeout_seconds'],cwd=BASE/'rpent',env=env)
        receipt=read(dest/'receipt.json') if (dest/'receipt.json').is_file() else {}
        actions=sum(1 for _ in (dest/'native_steps/teacher').glob('step-*.npz'))
        passed=bool(receipt.get('successful_teacher_candidate') and receipt.get('teacher_executed') and
                    receipt.get('final_status',{}).get('eval_success') and actions)
        method='earlier_observed_failure_and_teacher_geometry' if alternate else ('identical_prior_program' if reuse else 'observed_failure_and_previous_outcome')
        if passed:
            row.update(status='recovered',recovery_deferred=False,recovery_run=str(dest),
                training_segments=[dict(run=str(dest),phases=['prefix_replay','teacher'])],
                pipeline_recheck=dict(method=method,entry_prefix=entry['prefix_steps']),time=time.time())
            write(case/'done.json',row)
        return dict(task=task,seed=seed,gpu=gpu,method=method,prefix=entry['prefix_steps'],native_success=passed,
                    executed=(dest/'teacher_program.executed.py').is_file(),
                    actions=actions,
                    result=(dest/'teacher-program-result.json').exists(),error=read(dest/'error.json') if (dest/'error.json').exists() else None)


if __name__=='__main__':
    plan=read(BASE/'collection-queue.json')
    assert plan['physical_gpus']==[5,6]
    if sys.argv[1:]==['--report']:
        report(plan)
        sys.exit(0)
    if sys.argv[1:]==['--handover-entry']:
        reselect(plan)
        sys.exit(0)
    if sys.argv[1:]==['--handover-execute']:
        # Reuse one slot released by the two matched stamp replays.
        while True:
            for earlier,gpu in ((100017,5),(100049,6)):
                old=Path(plan['output'])/'stamp_seal'/f'seed-{earlier}'
                previous=old/'recheck-context-1206'
                if not any((previous/f).is_file() for f in ('receipt.json','error.json')):continue
                with (old/'recovery-worker.lock').open('a') as lock:
                    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:continue
                result=recheck(plan,100006,gpu,False,'handover_block',alternate=True)
                write(BASE/'results/recovery-matched-handover-1206.json',result)
                print(json.dumps(result))
                sys.exit(0)
            time.sleep(5)
    with (BASE/'results/recheck-context-1206.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with ThreadPoolExecutor(max_workers=2) as executor:
            results=[executor.submit(recheck,plan,seed,gpu,reuse) for seed,gpu,reuse in ((100017,5,True),(100049,6,False))]
            rows=[future.result() for future in results]
        write(BASE/'results/recovery-matched-cases-1206.json',dict(time=time.time(),cases=rows))
        print(json.dumps(rows))
