"""Compare recorded failure recoveries of the mug and stamp at known intervention states."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time

BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/'inference'))
from natural_failure_pipeline import execute,read,write


def run(seed,gpu,attempt,variant,correction_minutes=None):
    plan=read(BASE/'collection-queue.json')
    assert plan['physical_gpus']==[5,6] and gpu in plan['physical_gpus']
    pregrasp=variant in ('official-pregrasp','upstream-pregrasp')
    task='stamp_seal' if pregrasp or variant=='official-stamp' else 'hanging_mug'
    case=Path(plan['output'])/task/f'seed-{seed}'
    if correction_minutes is not None and correction_minutes <= 0:
        raise ValueError('correction minutes must be positive')
    run_name=f'{variant}-{correction_minutes}m' if correction_minutes is not None else variant
    output=case/f'recheck-{run_name}-1206'
    with (case/'recovery-worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        record=read(case/'done.json')
        if record['status']!='natural_failure' and not output.exists():
            return dict(seed=seed,skipped=record['status'])
        previous=case/f'recovery-{attempt:02d}'
        previous_program=previous/'teacher_program.executed.py'
        entry=read(case/'failure-entry.json')['prefix_steps']
        policy=case/'policy'
        if pregrasp:
            from official_entries import stamp_pregrasp_entry
            earlier=stamp_pregrasp_entry(policy,read(case/'failure-entry.json'))
            if earlier is None:return dict(seed=seed,skipped='no earlier supported grasp')
            earlier.update(task=task,seed=seed)
            write(case/'official-pregrasp-entry-1206.json',earlier)
            write(BASE/'results'/f'stamp-pregrasp-entry-1206.json',earlier)
            assert earlier['source_run']==str(policy) and 0<earlier['prefix_steps']<entry
            entry=earlier['prefix_steps']
        if not output.exists():
            teacher=previous/'teacher.py' if variant=='split-budget' else case/f'{run_name}-teacher-1206/teacher.py'
            if variant=='split-budget':
                assert not (previous/'receipt.json').exists() and previous_program.read_bytes()==teacher.read_bytes()
            else:
                teacher.parent.mkdir(exist_ok=True)
                filename='stamp_official_stage.py' if task=='stamp_seal' else 'mug_geometry_teacher.py'
                teacher.write_bytes((BASE/'inference'/filename).read_bytes())
                instruction=('Place the stamp on the colored target and release it.' if task=='stamp_seal'
                             else 'Use the right hand to seat the held mug handle on the rack and release it.')
                metadata=dict(recovery_instruction=instruction,source=filename,restart_official_grasp=pregrasp)
                if task=='stamp_seal':
                    from expert_stages import STAMP_PLACEMENT_PRE_DIS
                    metadata['placement_pre_dis_m']=STAMP_PLACEMENT_PRE_DIS if variant=='upstream-pregrasp' else .1
                write(teacher.with_suffix('.json'),metadata)
            template=read(BASE/'inference/agent_monitor_smoke_argv.json')
            argv=[sys.executable,'-Bu',str(BASE/'inference/behavior_recovery_smoke.py')]
            for key in ('--vla-backend','--pi05-python','--pi05-rlinf-repo','--vla-model-path','--task-config'):
                argv+=[key,template[template.index(key)+1]]
            argv+=['--task-name',task,'--seed',str(seed),'--cuda-device',str(gpu),'--output-dir',str(output),
                   '--request-json',str(policy/'request.json'),'--replay-source-run',str(policy),
                   '--replay-prefix-steps',str(entry),'--teacher-script',str(teacher),
                   '--max-episode-steps',str(plan['teacher_collection_step_limit'])]
            env={**os.environ,**read(BASE/'inference-environment.json'),'CUDA_VISIBLE_DEVICES':str(gpu),
                 'RPENT_VISUAL_STAGE_TOOLS':'1','RPENT_SHARED_POLICY':'1','RPENT_CAPTURE_TIMING':'1',
                 'RPENT_CAPTURE_CAMERAS':plan.get('capture_cameras','policy3'),'RPENT_RAY_SPP':str(plan.get('ray_spp',32)),
                 'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PYTHONPATH':str(BASE/'rpent')}
            execute(argv,case/f'{run_name}-1206.log',plan['recovery_timeout_seconds'],cwd=BASE/'rpent',env=env,corrective_run=output,
                    corrective_budget=60*correction_minutes if correction_minutes is not None else None)
        receipt=read(output/'receipt.json') if (output/'receipt.json').exists() else {}
        actions=output/'native_steps/teacher/steps.jsonl'
        n=sum(1 for _ in actions.open()) if actions.is_file() else 0
        passed=receipt.get('successful_teacher_candidate') is True and n>0
        if passed:
            record.update(status='recovered',recovery_deferred=False,recovery_run=str(output),
                          training_segments=[dict(run=str(output),phases=['prefix_replay','teacher'])],
                          pipeline_recheck=dict(method=run_name,source_attempt=attempt,entry_prefix=entry),time=time.time())
            write(case/'done.json',record)
        program=output/'teacher_program.executed.py'
        result=dict(task=task,seed=seed,variant=variant,prefix=entry,corrective_actions=n,
                    identical_code=program.is_file() and previous_program.is_file() and program.read_bytes()==previous_program.read_bytes(),
                    native_success=passed,final_status=receipt.get('final_status'),model_calls=0,correction_minutes=correction_minutes,
                    process_timeout=read(output/'process-timeout.json') if (output/'process-timeout.json').exists() else None,
                    allotted_extra=read(output/'corrective-budget.json') if (output/'corrective-budget.json').exists() else None,
                    error=read(output/'error.json') if (output/'error.json').exists() else None)
        name='stamp' if task=='stamp_seal' else 'mug'
        write(BASE/'results'/f'{name}-{run_name}-{seed}-1206.json',result)
        return result


def review_recorded_case(row,manifest,description):
    from random_collected_review import OUT, dump, process
    run=Path(row['recovery_run'])
    if row['status']!='recovered' or not read(run/'receipt.json').get('successful_teacher_candidate'):
        raise ValueError('Only a recorded native recovery can enter the gallery')
    task,seed=row['task'],row['seed']
    entry=dict(task=task,seed=seed,status='recovered',name=f'recovered-{task}-{seed}')
    folder=OUT/entry['name'];folder.mkdir(exist_ok=True)
    dump(folder/'selected.json',dict(complete=True,episodes=[row]))
    result=process(entry)
    draw=read(manifest)['draw'] if manifest.is_file() else []
    if not any(prior['name']==entry['name'] for prior in draw):draw.append(entry)
    dump(manifest,dict(draw=draw,method=description))
    return result


def review_confirmed_case():
    from random_collected_review import OUT
    plan=read(BASE/'collection-queue.json')
    manifest=OUT/'mug-recovery-sample.json'
    if manifest.is_file() and read(manifest).get('draw'):return read(manifest)
    for seed,variant in ((100038,'expert-pose'),(100024,'split-budget')):
        case=Path(plan['output'])/'hanging_mug'/f'seed-{seed}'
        row=read(case/'done.json')
        matched=case/f'recheck-{variant}-1206'
        if row['status']!='recovered' or Path(row['recovery_run'])!=matched:continue
        if not read(matched/'receipt.json').get('successful_teacher_candidate'):continue
        return review_recorded_case(row,manifest,'First native-success matched mug recheck sent through the existing annotation and joint reader.')
    return {'draw':[]}


if __name__=='__main__':
    if sys.argv[1:]==['--review-success']:
        print(json.dumps(review_confirmed_case()));sys.exit()
    if len(sys.argv)==4 and sys.argv[1]=='--review-recorded':
        from random_collected_review import OUT
        plan=read(BASE/'collection-queue.json')
        task,seed=sys.argv[2],int(sys.argv[3])
        if not any(item['task']==task for item in plan['episodes']):raise ValueError('Unknown task')
        row=read(Path(plan['output'])/task/f'seed-{seed}'/'done.json')
        print(json.dumps(review_recorded_case(row,OUT/'official-recovery-samples.json',
            'Genuine policy failures repaired using native task geometry and checked in the training reader.')));sys.exit()
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',required=True,type=int)
    parser.add_argument('--gpu',required=True,type=int)
    parser.add_argument('--attempt',type=int,required=True)
    parser.add_argument('--correction-minutes',type=int,help='Real-time allowance for this isolated diagnostic after motion begins')
    parser.add_argument('--variant',choices=['split-budget','expert-pose','official-stamp','official-pregrasp','upstream-pregrasp'],required=True)
    print(json.dumps(run(**vars(parser.parse_args()))))
