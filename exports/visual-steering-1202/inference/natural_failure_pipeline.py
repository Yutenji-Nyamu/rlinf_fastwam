"""Resume all-task natural trials, retain successes, and debug recovery on actual failures.

Reuses the accepted RPent loop and replay/teacher execution driver. GPU ownership
is provided by the existing 5/6 queue; this script never manages other GPU jobs.
"""
from __future__ import annotations
import argparse,json,os,subprocess,sys,time
from pathlib import Path

BASE=Path(__file__).resolve().parents[1]

def read(path):return json.loads(path.read_text())
def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);pending=path.with_suffix('.next')
    pending.write_text(json.dumps(value,ensure_ascii=False,indent=2));pending.replace(path)
def replace_arg(argv,name,value):
    argv[argv.index(name)+1]=str(value)
def execute(argv,log,timeout):
    with log.open('w') as stream:
        result=subprocess.Popen(argv,stdout=stream,stderr=subprocess.STDOUT)
        try:return result.wait(timeout)
        except subprocess.TimeoutExpired:
            result.terminate()
            try:result.wait(30)
            except subprocess.TimeoutExpired:result.kill();result.wait()
            return 124

def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);p.add_argument('--tasks',nargs='*')
    a=p.parse_args();plan=read(a.plan);root=Path(plan['output']);root.mkdir(parents=True,exist_ok=True)
    assert plan['physical_gpus']==[5,6]
    template=read(BASE/'inference/agent_monitor_smoke_argv.json')
    source_cache=Path(plan['source_cache']);records=[]
    for item in plan['episodes']:
        task,seed=item['task'],item['seed']
        if a.tasks and task not in a.tasks:continue
        run=root/task/f'seed-{seed}';trial=run/'policy'
        if (run/'done.json').exists():
            previous=read(run/'done.json')
            finished_failure=(previous['status']=='natural_failure' and
                (not previous.get('failure',{}).get('recoverable') or
                 previous.get('recovery_attempt_budget',0)>=plan['recovery_attempts']))
            if previous['status'] in ('natural_success','recovered') or finished_failure:
                records.append(previous);continue
        run.mkdir(parents=True,exist_ok=True)
        if (trial/'collection.json').exists():
            previous=read(trial/'collection.json')
            if not previous['policy_actions'] or previous['policy_status'].get('eval_success') not in (True,False):
                trial.rename(run/f'policy-infrastructure-{time.time_ns()}')
        if not (trial/'collection.json').exists():
            argv=list(template);argv[1]=str(BASE/'inference/agent_collect.py')
            for name,value in [('--task-name',task),('--seed',seed),('--output-dir',trial),
                ('--max-episode-steps',item['native_step_limit']),('--planner-timeout-s',plan['agent_timeout_seconds']),
                ('--smoke-prompt-file',BASE/'inference/natural_collection_prompt.txt')]:replace_arg(argv,name,value)
            rc=execute(argv,run/'policy.log',plan['agent_timeout_seconds']+180)
            if not (trial/'collection.json').exists():
                records.append(dict(task=task,seed=seed,status='collection_error',returncode=rc));continue
        summary=read(trial/'collection.json');status=summary['policy_status'];source=source_cache/'envs'/f'{task}.py'
        row=dict(task=task,seed=seed,policy_run=str(trial),policy_actions=summary['policy_actions'])
        if status.get('eval_success') is True:
            row.update(status='natural_success',training_segments=[dict(run=str(trial),phase='policy')])
        elif status.get('eval_success') is False and summary['policy_actions']>0:
            selection=run/'failure-entry.json'
            if not selection.exists():
                rc=execute([sys.executable,'-uB',str(BASE/'inference/select_failure_entry.py'),
                    '--run',str(trial),'--task-source',str(source),'--output',str(selection)],run/'selection.log',280)
                if rc or not selection.exists():
                    records.append({**row,'status':'failure_selection_error'});continue
            entry=read(selection);row.update(status='natural_failure',failure=entry,
                                            recovery_attempt_budget=plan['recovery_attempts'])
            feedback=None
            if entry['recoverable']:
                executed_candidate=False
                for attempt in range(plan['recovery_attempts']):
                    dest=run/f'recovery-{attempt+1:02d}'
                    if dest.exists() and not (dest/'teacher_program.executed.py').exists():
                        dest.rename(run/f'recovery-infrastructure-{attempt+1:02d}-{time.time_ns()}')
                    if not dest.exists():
                        argv=[sys.executable,'-uB',str(BASE/'inference/behavior_recovery_smoke.py')]
                        for key in ['--vla-backend','--pi05-python','--pi05-rlinf-repo','--vla-model-path','--task-config','--cuda-device']:
                            argv += [key,template[template.index(key)+1]]
                        argv+=['--task-name',task,'--seed',str(seed),'--output-dir',str(dest),
                            '--request-json',str(trial/'request.json'),'--replay-source-run',str(trial),
                            '--replay-prefix-steps',str(entry['prefix_steps']),'--teacher-script',str(dest/'teacher.py'),
                            '--teacher-task-source',str(source),'--teacher-wait-seconds','180',
                            '--max-episode-steps',str(plan['teacher_collection_step_limit'])]
                        if feedback:argv+=['--teacher-feedback',str(feedback)]
                        rc=execute(argv,run/f'recovery-{attempt+1:02d}.log',plan['recovery_timeout_seconds'])
                    receipt=read(dest/'receipt.json') if (dest/'receipt.json').exists() else {}
                    executed_candidate|=(dest/'teacher_program.executed.py').exists()
                    if receipt.get('successful_teacher_candidate'):
                        row.update(status='recovered',recovery_run=str(dest),
                            training_segments=[dict(run=str(dest),phases=['prefix_replay','teacher'])]);break
                    feedback=run/f'feedback-{attempt+1:02d}.json'
                    write(feedback,dict(prior_program=(dest/'teacher.py').read_text() if (dest/'teacher.py').exists() else '',
                        receipt=receipt,error=read(dest/'error.json') if (dest/'error.json').exists() else None))
                if not executed_candidate:row['status']='recovery_error'
        else:row['status']='collection_error'
        row['time']=time.time()
        if row['status'] in ('natural_success','natural_failure','recovered'):write(run/'done.json',row)
        records.append(row)
        write(root/'progress.json',dict(episodes=records,complete=False))
        print(json.dumps(row,ensure_ascii=False),flush=True)
    # This certifies collection completion, never training-data completeness.
    complete=not plan.get('partial',False) and len(records)==len(plan['episodes']) and all(r['status'] not in
        ('collection_error','failure_selection_error','recovery_error') for r in records)
    result=dict(complete=complete,episodes=records,time=time.time())
    write(root/('COLLECTION_COMPLETE.json' if complete else 'progress.json'),result)
    return 0 if complete or a.tasks or plan.get('partial',False) else 1

if __name__=='__main__':raise SystemExit(main())
