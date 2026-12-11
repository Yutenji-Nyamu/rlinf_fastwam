"""Sorting slot-2 runs and privileged routed evaluation on the fixed 192 scenes."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from omegaconf import OmegaConf, open_dict
from size_runtime import B, OUT
from size_eval192_weights import HOT, candidates
from size_official_cohort import read, save

OBJECTS = ('small','middle','large')
BASE_JOB = 'prompt-task-256-cspd-adamw'
PARENT = HOT/BASE_JOB/'step-50000'
TR = B/'training'
FAST = B/'size-ranking-1207/slot2-training'
STEPS = {'small': 40000, 'middle': 30000, 'large': 30000}
LR_DECAY_STEPS = 30000

def prepare(name, smoke=False):
    job_name = f'slot2-{name}-256-adamw' + ('-probe' if smoke else '')
    path = FAST/job_name
    path.mkdir(parents=True,exist_ok=True)
    job = OUT/'training'/job_name
    if not job.exists():job.symlink_to(path,target_is_directory=True)
    if job.resolve()!=path.resolve():raise ValueError(job)
    raw = read(OUT/'size-subtask-pools.json')['objects'][name]['raw']
    if len(raw)!=50 or len({r['scene'] for r in raw})!=50:raise ValueError(name)
    manifest = path/'subtask-windows.json'
    save(manifest,{'raw':raw})
    cfg=OmegaConf.load(sorted((OUT/'training'/BASE_JOB/'launches').glob('*/size_ranking.yaml'))[-1])
    cfg.runner.logger.log_path=str(job.parent)
    cfg.runner.logger.experiment_name=job.name
    cfg.runner.resume_dir=None
    cfg.runner.max_steps=2 if smoke else STEPS[name]
    cfg.runner.save_interval=2 if smoke else 500
    cfg.actor.optim.total_training_steps=LR_DECAY_STEPS
    cfg.actor.frozen_prompt=str(PARENT/'size_prompt.pt')
    with open_dict(cfg.actor):
        cfg.actor.size_initial_guide_from_task = name in ('middle','large') and not smoke
        profile_step = os.getenv(f'SIZE_SLOT2_{name.upper()}_PROFILE_STEP')
        if profile_step and not smoke:
            cfg.actor.size_profile_update = int(profile_step)
    cfg.data.size_manifest=str(manifest)
    with open_dict(cfg.data):cfg.data.size_phase_clip=True
    # Inherit the parent's measured performance settings unless the two-slot trial
    # establishes that this shape needs a different activation or batch layout.
    policy = FAST/'performance-policy.json'
    if policy.is_file():
        perf = read(policy)
        cfg.actor.size_retained_layers = perf['layers']
        cfg.actor.size_saved_mlp_layers = perf['mlp_layers']
        if perf.get('slot2_attention_mode'):
            with open_dict(cfg.actor):
                cfg.actor.size_slot2_attention_mode = perf['slot2_attention_mode']
        single_option = {} if perf.get('slot2_attention_mode') else perf.get('slot2_verified_flags', {})
        for key, value in single_option.items():
            if key not in ('size_sort_gate', 'size_share_joint_angles', 'size_final_action_queries'):
                raise ValueError(key)
            with open_dict(cfg.actor):
                cfg.actor[key] = value
        if cfg.actor.micro_batch_size != perf['micro']:
            cfg.actor.micro_batch_size = perf['micro']
            with open_dict(cfg.actor):
                cfg.actor.pop('size_shared_vision_key', None)
    assert cfg.actor.global_batch_size==32 and cfg.actor.prompt_length==256
    assert cfg.actor.optim.lr==.01 and cfg.actor.optim.min_lr==.001
    assert read(PARENT/'size_policy.json')['step']==50000
    run=job/'launches'/str(time.time_ns())
    run.mkdir(parents=True)
    OmegaConf.save(cfg,run/'size_ranking.yaml')
    save(job/'recipe.json',dict(object=name,stage='subtask',rows=256,steps=cfg.runner.max_steps,manifest=manifest.name,
         frozen=str(PARENT),frames=sum(b-a for row in raw for a,b in row['spans'])))
    return job,run,cfg

def train(q,name,smoke=False):
    policy = FAST/'performance-policy.json'
    if not smoke and policy.is_file():
        measured = read(policy)
        if measured.get('name') == 'parent16' and not measured.get('refined'):
            report = Path(measured['report'])
            baseline = read(report)[measured['reference']]['seconds']
            if measured['seconds'] > baseline:
                subprocess.run([q.PY, '-uB', str(TR/'size_slot2_restore_trial.py'), '--refine',
                    '--slot', str(Path(measured['checkpoint']).parents[1]),
                    '--parent', str(OUT/'training'/BASE_JOB), '--checkpoint', measured['checkpoint'],
                    '--output', str(report.parent), '--policy', str(policy)],
                    cwd=B, env=dict(os.environ, PYTHONPATH=os.pathsep.join((str(TR),str(B/'rlinf'),
                        os.environ.get('PYTHONPATH','')))), check=True)
    job,run,cfg=prepare(name,smoke)
    final=job/'checkpoints'/f'global_step_{cfg.runner.max_steps}'
    if not (final/'size_complete.json').exists():
        q.status('slot2_validation' if smoke else 'slot2_training',object=name,steps=cfg.runner.max_steps,directory=str(job))
        env=dict(os.environ,PYTHONPATH=os.pathsep.join((str(TR),str(B/'rlinf'),os.environ.get('PYTHONPATH',''))),
                 JAX_PLATFORMS='cpu',XLA_PYTHON_CLIENT_PREALLOCATE='false',RLINF_CODE_WORKING_DIR=str(B/'rlinf'),
                 RLINF_PATH_ENV_MERGE_MODE='override')
        cmd=[q.PY,'-uB',str(TR/'acceptance_driver.py'),'--config-dir',str(run),'--config-name','size_ranking',
             '--runtime',str(B/'rlinf'),'--receipt-dir',str(run),'--namespace','VisualSteeringSftSizeSubtask']
        with (run/'driver.log').open('ab') as log:subprocess.run(cmd,env=env,cwd=B,stdout=log,stderr=subprocess.STDOUT,check=True)
    import torch
    s=torch.load(final/'size_prompt.pt',map_location='cpu',weights_only=True)
    t=torch.load(PARENT/'size_prompt.pt',map_location='cpu',weights_only=True)
    assert s['order']==['guide','task'] and all(torch.equal(s['task'][k],t['task'][k]) for k in ('vision','action'))
    return job

def run(q,bank,results):
    from size_eval192_queue import score
    selections={n:candidates(train(q,n).name,STEPS[n]) for n in OBJECTS}
    parent=read(PARENT/'size_policy.json')
    for idx,role in enumerate(('final','best','early')):
        folder=HOT/('slot2-privileged-'+role)
        folder.mkdir(exist_ok=True)
        tables={'task':dict(checkpoint=str(PARENT),table='task')}
        steps={}
        for name in OBJECTS:
            choice=selections[name][idx]
            assert choice['roles']==[role]
            tables['subtask_'+name]=dict(checkpoint=choice['fast'],table='guide')
            steps[name]=choice['step']
        spec=dict(base_model=parent['base_model'],scheduler='privileged-placement-v2',tables=tables,steps=steps)
        dest=folder/'size_slots.json'
        if dest.exists() and read(dest)!=spec:raise RuntimeError('Existing evaluation bank differs')
        save(dest,spec)
        row=dict(model='slot2-privileged-'+role,label=folder.name+q.EXPANDED_PROTOCOL,step=steps['small'],
                 fast=str(folder),roles=[role],subtask_steps=steps)
        score(q,bank,[row],results)
        ref=OUT/'evaluation96'/(BASE_JOB+'-step-50000'+q.EXPANDED_PROTOCOL)/'formal/A'
        dest=OUT/'evaluation96'/row['label']/'formal/A'
        paired={'both':0,'only_slot1':0,'only_routed':0,'neither':0}
        counts={}
        for seed in bank['seeds']:
            episode=f'seed-{seed}'
            a=read(ref/episode/'result.json')['native_success']
            b=read(dest/episode/'result.json')['native_success']
            key=('both' if b else 'only_slot1') if a else ('only_routed' if b else 'neither')
            paired[key]+=1
            chunks=[json.loads(line) for line in (dest/episode/'chunks.jsonl').read_bytes().splitlines()]
            if chunks[0]['route']!=['subtask_small','task']:raise ValueError(f'Missing initial route in {episode}')
            finished=len(chunks[-1]['finished'])
            counts[finished]=counts.get(finished,0)+1
        save(dest/'slot2-comparison.json',dict(role=role,steps=steps,paired=paired,finished_blocks=counts))

def validate(q,bank):
    folder=FAST/'routing-check'
    receipt=folder/'probe.json'
    if receipt.is_file():return
    from contextlib import ExitStack
    from size_runtime import setting, AP, environment
    from size_training_cohort192 import BANK
    job=train(q,'small',smoke=True)
    ck=job/'checkpoints/global_step_2'
    folder.mkdir(exist_ok=True)
    base=read(PARENT/'size_policy.json')['base_model']
    tables={'task':dict(checkpoint=str(PARENT),table='task')}
    for n in OBJECTS:tables['subtask_'+n]=dict(checkpoint=str(ck),table='guide')
    save(folder/'size_slots.json',dict(base_model=base,scheduler='privileged-placement-v1',tables=tables))
    seed=bank['seeds'][0]; card=5; port=63655
    out=folder/'episode';out.mkdir(exist_ok=True)
    with ExitStack() as stack:
        server=q.start_service(stack,[sys.executable,str(B/'ops/size_runtime.py'),str(card),'policy','--model-path',str(folder),
             '--rlinf-repo',setting('--pi05-rlinf-repo'),'--port',str(port),'--max-batch','16','--metrics',str(folder/'batches.jsonl')],port,folder/'policy.log')
        q.wait_services([server])
        args=['--condition','A','--checkpoint',str(folder),'--policy-endpoint',f'http://127.0.0.1:{port}',
              '--instruction-manifest',str(BANK),'--output',str(out),'--seeds',str(seed)]
        with (folder/'rollout.log').open('wb') as log:
            subprocess.run([sys.executable,str(B/'ops/size_runtime.py'),str(card),'episode',*args],cwd=B,stdout=log,stderr=subprocess.STDOUT,check=True)
    ep=out/f'seed-{seed}';result=read(ep/'result.json')
    chunks=[json.loads(l) for l in (ep/'chunks.jsonl').read_bytes().splitlines()]
    assert result['calls']==len(chunks) and chunks[0]['route']==['subtask_small','task']
    events=[{'end':c['end'],'finished':c['finished']} for i,c in enumerate(chunks) if c['finished']!=(chunks[i-1]['finished'] if i else [])]
    report=dict(seed=seed,steps=result['steps'],calls=len(chunks),events=events,success=result['native_success'],
                training_steps=2,frozen_task_verified=True,other_routes_share_probe_weights=True,
                active_routes=sorted({tuple(c['route']) for c in chunks}))
    save(receipt,report);save(B/'public/size-slot2-smoke.json',report)
