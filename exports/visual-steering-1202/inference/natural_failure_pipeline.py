"""Resume all-task natural trials, retain successes, and debug recovery on actual failures.

Reuses the accepted RPent loop and replay/teacher execution driver. GPU ownership
is provided by the existing 5/6 queue; this script never manages other GPU jobs.
"""
from __future__ import annotations
import argparse,json,os,re,shutil,signal,subprocess,sys,time
from pathlib import Path

BASE=Path(__file__).resolve().parents[1]

def read(path):return json.loads(path.read_text())
def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);pending=path.with_suffix('.next')
    pending.write_text(json.dumps(value,ensure_ascii=False,indent=2));pending.replace(path)
def replace_arg(argv,name,value):
    argv[argv.index(name)+1]=str(value)


def resume_paused_attempt(case, dest, snapshot):
    """On a later restart, preserve one interrupted run and reuse its exact teacher."""
    if not snapshot.is_file():
        return None
    data=read(snapshot)
    for row in data['interrupted']:
        if (case.name!=f"seed-{row['seed']}" or case.parent.name!=row['task'] or not row['attempts']):
            continue
        last=row['attempts'][-1]
        if last['name']!=dest.name or last['receipt'] or last['observed_terminal']:
            return None
        archived=case/f"{dest.name}-paused-{int(data['paused_at'])}"
        if not archived.exists() and dest.is_dir() and not (dest/'receipt.json').exists():
            dest.rename(archived)
        if archived.is_dir() and not dest.exists():
            for name in ('teacher_program.executed.py','teacher.py'):
                if (archived/name).is_file():
                    return archived/name
    return None

def is_finished_failure(summary,returncode):
    status=summary['policy_status']
    return (status.get('eval_success') is False and summary['policy_actions']>0 and
            (returncode==0 or summary.get('run_finished_normally') is True) and
            status.get('policy_actions')==summary['policy_actions'])

def route_error(log):
    if not log.is_file():return False
    with log.open('rb') as stream:
        stream.seek(max(0,log.stat().st_size-12000));tail=stream.read().lower()
    return any(message in tail for message in (b'workspace routing discovery failed',
        b'failed to connect to proxy', b'proxyconnect tcp', b'proxy error: tunnel connection failed'))

def teacher_route_unavailable(attempt_dir):
    if any((attempt_dir/name).is_file() for name in ('teacher.py','teacher_program.executed.py','receipt.json')):
        return False
    return route_error(attempt_dir/'teacher-generation.log')

def recovery_infrastructure_error(attempt_dir):
    if teacher_route_unavailable(attempt_dir):
        return 'teacher_route_unavailable'
    if any((attempt_dir/name).is_file() for name in
           ('ready-for-teacher.json','teacher.py','teacher_program.executed.py','receipt.json')):
        return None
    error=attempt_dir/'error.json'
    if error.is_file():
        message=read(error).get('error','')
        if 'env.reset: HTTP request failed: timed out' in message:
            return 'env_reset_timeout'
        if 'client connect failed: env_meta mismatch:' in message:
            return 'env_identity_mismatch'
    return None

def backoff_on_route_error(root, seed, mark=False):
    # Multiple episode workers share a single network route. After a confirmed
    # outage, briefly stagger their next SDK requests without touching the sim.
    marker=root/'parallel-runtime'/'sdk-route-unavailable'
    if mark:
        marker.parent.mkdir(parents=True,exist_ok=True);marker.touch()
    elif marker.is_file():
        remaining=marker.stat().st_mtime+25+(seed%11)-time.time()
        if remaining>0:time.sleep(min(36,remaining))

def recovery_feedback(dest,receipt):
    info=dict(prior_program=(dest/'teacher.py').read_text() if (dest/'teacher.py').exists() else '',
              receipt={k:receipt[k] for k in ('teacher_executed','replay_prefix_steps','final_status','successful_teacher_candidate') if k in receipt},
              error=read(dest/'error.json') if (dest/'error.json').exists() else None)
    rejected=dest/'last-rejected-motion.json'
    if rejected.is_file():info['last_rejected_motion']=read(rejected)
    contact=dest/'last-grasp-contact.json'
    if contact.is_file():info['last_completed_grasp_contact']=read(contact)
    diagnostic=dest/'native-goal-diagnostic.json'
    if diagnostic.is_file():info['previous_final_goal_measurement']=read(diagnostic)
    call_log=dest/'native-teacher-calls.json'
    if receipt.get('has_corrective_action') is False and call_log.is_file():
        calls=read(call_log)
        if calls and set(calls)<= {'expert_scene','finger_contacts'}:
            info['read_state_without_motion']=dict(calls=calls,executed_actions=0)
    timeout_receipt=dest/'process-timeout.json'
    if timeout_receipt.is_file():info['previous_process_timeout']=read(timeout_receipt)
    readings=dest/'teacher-goal-readings.json'
    if readings.is_file():
        # Two consecutive object measurements distinguish a completed arm motion from a missed grasp.
        recent=read(readings)[-2:]
        if recent:info['last_object_measurements']=recent
    path=dest/'teacher-program-result.json'
    if path.is_file():
        result=read(path).get('return')
        # Exact native feedback for the next correction. Long motion traces remain on disk.
        if len(json.dumps(result,ensure_ascii=False))<=3500:
            info['execution_result']=result
        else:
            if isinstance(result,dict):
                for key in ('stopped','reason','error'):
                    if isinstance(result.get(key),str) and result[key]:
                        info['program_stop_reason']=result[key][:300]
                        break
            issues=[]
            def collect(obj):
                if len(issues)>=12:return
                if isinstance(obj,dict):
                    details={k:v for k,v in obj.items() if k in ('error','reason','step','stage','plan_failed','stop_reason','success') and isinstance(v,(str,int,float,bool))}
                    is_issue=details.get('error') or details.get('plan_failed') or details.get('success') is False or details.get('stop_reason') in ('plan_failed','runtime_failure','budget_exhausted')
                    if is_issue:issues.append({k:str(v)[:240] if isinstance(v,str) else v for k,v in details.items()})
                    for v in obj.values():collect(v)
                elif isinstance(obj,list):
                    for v in obj:collect(v)
            collect(result)
            if issues:info['execution_issues']=issues
    return info

def rejected_initialization(summary,message,environment_log):
    if summary['policy_actions']:return None
    mismatch=re.search(r'RoboTwin exact seed mismatch: requested (\d+), initialized (\d+)',message)
    if mismatch:
        return dict(requested_seed=int(mismatch[1]),suggested_seed=int(mismatch[2]),
                    reason='native reset advanced the seed before any policy action')
    if 'SubEnv 0 reset error' in message and 'Objects is unstable in seed(' in environment_log:
        return dict(reason='native object-stability reset failed before any policy action')
    return None
def corrective_time_remaining(directory,budget,now):
    started=directory/'teacher_program.executed.json'
    actions=directory/'native_steps/teacher/steps.jsonl'
    if not started.is_file() or not actions.is_file() or not actions.stat().st_size:
        return 0
    return max(0,min(budget,budget-(now-started.stat().st_mtime)))

def execute(argv,log,timeout,*,cwd=None,env=None,corrective_run=None,corrective_budget=None):
    with log.open('w') as stream:
        result=subprocess.Popen(argv,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True,cwd=cwd,env=env)
        try:return result.wait(timeout)
        except subprocess.TimeoutExpired:
            if corrective_run is not None:
                budget=timeout if corrective_budget is None else corrective_budget
                extra=corrective_time_remaining(corrective_run,budget,time.time())
                if extra>0:
                    write(corrective_run/'corrective-budget.json',dict(
                        initial_budget_s=timeout,independent_correction_budget_s=budget,
                        remaining_correction_s=round(extra,2)))
                    try:return result.wait(extra)
                    except subprocess.TimeoutExpired:pass
                actions=corrective_run/'native_steps/teacher/steps.jsonl'
                count=0
                if actions.is_file():
                    with actions.open() as records:count=sum(1 for _ in records)
                write(corrective_run/'process-timeout.json',dict(
                    phase='correction' if (corrective_run/'teacher_program.executed.json').is_file() else 'setup_replay_or_generation',
                    native_correction_actions=count,
                    reason='wall_clock_budget_expired',budget_s=timeout,
                    independent_correction_budget_s=budget))
            try:os.killpg(result.pid,signal.SIGTERM)
            except ProcessLookupError:return result.wait()
            try:result.wait(30)
            except subprocess.TimeoutExpired:
                try:os.killpg(result.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                result.wait()
            return 124
        finally:
            # Only this episode's new session: never leave a failed simulator behind.
            try:os.killpg(result.pid,signal.SIGTERM)
            except ProcessLookupError:pass

def main():
    if (BASE/'DATA_CREATION_PAUSED.json').is_file():
        print('Data creation is paused.',flush=True)
        return 0
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);p.add_argument('--tasks',nargs='*')
    a=p.parse_args();plan=read(a.plan)
    if plan.get('partial') and plan.get('defer_recovery') is False and len(plan['episodes'])==1:
        import fcntl
        item=plan['episodes'][0]
        path=Path(plan['output'])/item['task']/f"seed-{item['seed']}"/'recovery-worker.lock'
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            return collect(plan,a.tasks)
    return collect(plan,a.tasks)


def collect(plan,tasks):
    root=Path(plan['output']);root.mkdir(parents=True,exist_ok=True)
    env_file=BASE/'inference-environment.json'
    if env_file.is_file():
        # A long-running coordinator may predate an approved project proxy change.
        for key,value in read(env_file).items():
            if key.lower() in ('http_proxy','https_proxy','all_proxy','no_proxy'):
                os.environ[key]=value
    progress=Path(plan.get('progress_path',root/'progress.json'))
    assert plan['physical_gpus']==[5,6]
    template=read(BASE/'inference/agent_monitor_smoke_argv.json')
    source_cache=Path(plan['source_cache']);records=[]
    for item in plan['episodes']:
        task,seed=item['task'],item['seed']
        if tasks and task not in tasks:continue
        run=root/task/f'seed-{seed}';trial=run/'policy'
        if (run/'done.json').exists():
            previous=read(run/'done.json')
            finished_failure=(previous['status']=='natural_failure' and not previous.get('recovery_deferred') and
                (not previous.get('failure',{}).get('recoverable') or
                 previous.get('recovery_attempt_budget',0)>=plan['recovery_attempts']))
            if previous['status'] in ('natural_success','recovered') or finished_failure:
                records.append(previous);continue
        run.mkdir(parents=True,exist_ok=True)
        rc=read(trial/'process-exit.json')['returncode'] if (trial/'process-exit.json').exists() else None
        if (trial/'collection.json').exists():
            previous=read(trial/'collection.json')
            if (not previous['policy_actions'] or previous['policy_status'].get('eval_success') not in (True,False) or
                (previous['policy_status'].get('eval_success') is False and not is_finished_failure(previous,rc))):
                trial.rename(run/f'policy-infrastructure-{time.time_ns()}')
        if not (trial/'collection.json').exists():
            argv=list(template);argv[1]=str(BASE/'inference/agent_collect.py')
            # At 16 environments/GPU the measured slow-window rate was 2.64 s/action.
            # Allow the unchanged native action budget to finish under render contention.
            wall_timeout=plan['agent_timeout_seconds']
            if int(plan.get('envs_per_gpu',0))>=16:
                wall_timeout=max(wall_timeout,3*int(item['native_step_limit'])+300)
            for name,value in [('--task-name',task),('--seed',seed),('--output-dir',trial),
                ('--max-episode-steps',item['native_step_limit']),('--planner-timeout-s',wall_timeout),
                ('--smoke-prompt-file',BASE/'inference/natural_collection_prompt.txt')]:replace_arg(argv,name,value)
            if 'execution_gpu' in plan:replace_arg(argv,'--cuda-device',plan['execution_gpu'])
            if plan.get('model_path'):replace_arg(argv,'--vla-model-path',plan['model_path'])
            if plan.get('policy_rlinf_repo'):replace_arg(argv,'--pi05-rlinf-repo',plan['policy_rlinf_repo'])
            if plan.get('policy_endpoint'):
                argv+=['--vla-endpoint',plan['policy_endpoint']]
            from model_budget import online_config, role_config
            online=role_config('online') if plan.get('evaluation_only') else online_config(task,seed,root)
            write(trial.parent/'online-model.json', dict(task=task, seed=seed, **online))
            replace_arg(argv,'--model',online['model']);replace_arg(argv,'--reasoning-effort',online['effort'])
            rc=execute(argv,run/'policy.log',wall_timeout+180)
            write(trial/'process-exit.json',dict(returncode=rc,time=time.time()))
            if not (trial/'collection.json').exists():
                records.append(dict(task=task,seed=seed,status='collection_error',returncode=rc));continue
        summary=read(trial/'collection.json');status=summary['policy_status'];source=source_cache/'envs'/f'{task}.py'
        row=dict(task=task,seed=seed,policy_run=str(trial),policy_actions=summary['policy_actions'])
        if status.get('eval_success') is True:
            row.update(status='natural_success',training_segments=[dict(run=str(trial),phase='policy')])
        elif is_finished_failure(summary,rc):
            if plan.get('evaluation_only'):
                row.update(status='natural_failure',recovery_deferred=False,evaluation_only=True,time=time.time())
                write(run/'done.json',row);records.append(row)
                write(progress,dict(episodes=records,complete=False))
                continue
            if plan.get('defer_recovery'):
                row.update(status='natural_failure',recovery_deferred=True,recovery_attempt_budget=0,time=time.time())
                write(run/'done.json',row);records.append(row)
                write(progress,dict(episodes=records,complete=False))
                print(json.dumps(row,ensure_ascii=False),flush=True)
                continue
            selection=run/'failure-entry.json'
            if not selection.exists():
                backoff_on_route_error(root,seed)
                rc=execute([sys.executable,'-uB',str(BASE/'inference/select_failure_entry.py'),
                    '--run',str(trial),'--task-source',str(source),'--output',str(selection)],run/'selection.log',280)
                if rc or not selection.exists():
                    if route_error(run/'selection.log'):
                        backoff_on_route_error(root,seed,mark=True)
                        row.update(status='natural_failure',recovery_deferred=True,recovery_attempt_budget=0,
                                   recovery_outcome='selection_route_unavailable',time=time.time())
                        write(run/'done.json',row)
                    records.append({**row,'status':'failure_selection_error'});continue
            entry=read(selection);row.update(status='natural_failure',failure=entry,
                                            recovery_attempt_budget=plan['recovery_attempts'])
            feedback=None
            if entry['recoverable']:
                executed_candidate=False
                for attempt in range(plan['recovery_attempts']):
                    dest=run/f'recovery-{attempt+1:02d}'
                    saved_program=resume_paused_attempt(run,dest,BASE/'results/data-freeze-by-task-1207.json')
                    if dest.exists() and not (dest/'teacher_program.executed.py').exists():
                        dest.rename(run/f'recovery-infrastructure-{attempt+1:02d}-{time.time_ns()}')
                    if not dest.exists():
                        if saved_program:
                            dest.mkdir()
                            shutil.copyfile(saved_program,dest/'teacher.py')
                            metadata=saved_program.parent/'teacher.json'
                            if metadata.is_file():shutil.copyfile(metadata,dest/'teacher.json')
                        argv=[sys.executable,'-uB',str(BASE/'inference/behavior_recovery_smoke.py')]
                        for key in ['--vla-backend','--pi05-python','--pi05-rlinf-repo','--vla-model-path','--task-config','--cuda-device']:
                            argv += [key,template[template.index(key)+1]]
                        if 'execution_gpu' in plan:replace_arg(argv,'--cuda-device',plan['execution_gpu'])
                        if plan.get('policy_endpoint'):argv+=['--vla-endpoint',plan['policy_endpoint']]
                        argv+=['--task-name',task,'--seed',str(seed),'--output-dir',str(dest),
                            '--request-json',str(trial/'request.json'),'--replay-source-run',str(trial),
                            '--replay-prefix-steps',str(entry['prefix_steps']),'--teacher-script',str(dest/'teacher.py'),
                            '--teacher-failure-entry',str(selection),
                            '--teacher-task-source',str(source),'--teacher-wait-seconds',
                            str(plan.get('teacher_generation_timeout_seconds',600)),
                            '--max-episode-steps',str(plan['teacher_collection_step_limit'])]
                        if feedback:argv+=['--teacher-feedback',str(feedback)]
                        os.environ['RPENT_TEACHER_MODEL_ROLE']='recovery_retry' if attempt==plan['recovery_attempts']-1 else 'recovery'
                        timeout=plan['recovery_timeout_seconds']
                        # Stamp 100049 took 28.8 minutes to record the successful official regrasp and placement.
                        budget=max(timeout,40*60) if task=='stamp_seal' and entry.get('restart_official_grasp') else None
                        rc=execute(argv,run/f'recovery-{attempt+1:02d}.log',timeout,corrective_run=dest,corrective_budget=budget)
                    receipt=read(dest/'receipt.json') if (dest/'receipt.json').exists() else {}
                    executed_candidate|=(dest/'teacher_program.executed.py').exists()
                    if receipt.get('successful_teacher_candidate'):
                        row.update(status='recovered',recovery_run=str(dest),
                            training_segments=[dict(run=str(dest),phases=['prefix_replay','teacher'])]);break
                    unavailable=recovery_infrastructure_error(dest)
                    if unavailable:
                        if unavailable=='teacher_route_unavailable':backoff_on_route_error(root,seed,mark=True)
                        row.update(recovery_deferred=True,recovery_attempt_budget=attempt,
                                   recovery_outcome=unavailable)
                        break
                    feedback=run/f'feedback-{attempt+1:02d}.json'
                    write(feedback,recovery_feedback(dest,receipt))
                    if task=='stamp_seal' and attempt+1<plan['recovery_attempts'] and not entry.get('restart_official_grasp'):
                        from official_entries import held_stamp_placement_rejected,stamp_pregrasp_entry
                        if held_stamp_placement_rejected(dest,receipt):
                            earlier=stamp_pregrasp_entry(trial,entry)
                            if earlier:
                                entry={**entry,**earlier}
                                selection=run/'official-pregrasp-retry.json'
                                write(selection,entry)
                if not executed_candidate and not row.get('recovery_deferred'):
                    # The configured repair budget is exhausted. Preserve the real
                    # failure and generation errors; do not spend again each restart.
                    row.update(status='natural_failure',recovery_deferred=False,
                               recovery_outcome='no_executable_candidate_within_budget')
        else:
            row['status']='collection_error'
            message=(run/'policy.log').read_text(errors='replace') if (run/'policy.log').exists() else ''
            env_log=trial/'robotwin_env_server.log'
            rejected=rejected_initialization(summary,message,env_log.read_text(errors='replace') if env_log.exists() else '')
            if rejected:
                row.update(status='initialization_rejected',**rejected)
                write(run/'initialization_rejected.json',row)
        if (row['status']=='natural_failure' and not plan.get('defer_recovery') and not row.get('recovery_deferred')
                and plan.get('execution_gpu') in (5,6) and not plan.get('evaluation_only')):
            from teacher_interface_replay import replay, saved_attempt
            if saved_attempt(run) is not None:
                retried=replay(run,plan,plan['execution_gpu'])
                if retried is not None:
                    if retried.get('native_success'):
                        row=read(run/'done.json')
                    elif retried.get('setup_error'):
                        row.update(recovery_deferred=True,recovery_outcome=retried['setup_error'])
                    row['interface_replay']=retried
        row['time']=time.time()
        if row['status'] in ('natural_success','natural_failure','recovered'):write(run/'done.json',row)
        records.append(row)
        write(progress,dict(episodes=records,complete=False))
        print(json.dumps(row,ensure_ascii=False),flush=True)
    # This certifies collection completion, never training-data completeness.
    complete=not plan.get('partial',False) and len(records)==len(plan['episodes']) and all(r['status'] not in
        ('collection_error','failure_selection_error','recovery_error') and not r.get('recovery_deferred') for r in records)
    result=dict(complete=complete,episodes=records,time=time.time())
    write(root/'COLLECTION_COMPLETE.json' if complete else progress,result)
    return 0 if complete or tasks or plan.get('partial',False) else 1

if __name__=='__main__':raise SystemExit(main())
