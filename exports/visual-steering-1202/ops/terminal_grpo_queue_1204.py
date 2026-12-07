"""Prepare terminal-reward GRPO and hand off at the configured predecessor.

Reuse the existing FP32 code and the existing exact-owner retry handoff. No GPU
process is started by stage(). The original CP47 remains in its original run.
"""
import argparse,fcntl,hashlib,json,os,shutil,signal,sys,time
from pathlib import Path

B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
OWNER=Path('/home/chenyiteng/deployment-20261127/bottle-score56')
OLD=Path('/home/chenyiteng/deployment-20261203/bottle-time256-fp32-56')
NEW=Path('/home/chenyiteng/deployment-20261204/bottle-terminal-fp32-56')
OUT=Path('/home/chenyiteng/results/bottle-terminal-fp32-56')
QUEUE=Path('/data/chenyiteng/deployment-20261008/bc-signal-tau-v1')
INDEX=Path('/data/chenyiteng/deployment-20261105/dsrl-fp32-accel/active-runs.json')
FIELDS=('training-environment.json','config/formal.yaml','config/final_eval.yaml',
        'native-g5.json','native-g6.json','plan.json')

def read(p):return json.loads(p.read_text())
def save(p,data):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.next');tmp.write_text(json.dumps(data,indent=2));tmp.replace(p)
def copy(a,b):
    b.parent.mkdir(parents=True,exist_ok=True)
    tmp=b.with_suffix(b.suffix+'.next');shutil.copy2(a,tmp);tmp.replace(b)
def route(s):return s.replace(str(Path('/home/chenyiteng/results')/OLD.name),str(OUT)).replace(str(OLD),str(NEW))

def stage():
    from omegaconf import OmegaConf
    if (NEW/'prepared.json').exists():return read(NEW/'prepared.json')
    p=read(OWNER/'plan.json');assert p['gpus']==[5,6] and p['training_source']==str(OLD/'source')
    NEW.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    assert not any(OUT.iterdir())
    source=NEW/'source'
    if not source.exists():source.symlink_to(OLD/'source',target_is_directory=True)
    assert source.resolve()==(OLD/'source').resolve()
    p.update(training_source=str(source),run=str(OUT),namespace='RLinf_bottle_terminal_fp32_56_1204',
             predecessors=[],protected_output=str(Path(p['protected_output']).with_name(NEW.name)))
    save(NEW/'plan.json',p)
    env=json.loads(route((OWNER/'training-environment.json').read_text()))
    assert env['DOJO_GRPO_DEPLOYMENT']==str(NEW) and env['RLINF_CODE_WORKING_DIR']==str(source)
    save(NEW/'training-environment.json',env)
    for g in (5,6):
        cfg=json.loads(route((OWNER/f'native-g{g}.json').read_text()))
        assert cfg['gpu']==g and cfg['training_reward']=='bottle_stages'
        cfg['training_reward']='binary';save(NEW/f'native-g{g}.json',cfg)
    (NEW/'config').mkdir(exist_ok=True)
    for phase in ('formal','final_eval'):
        cfg=OmegaConf.create(route((OWNER/f'config/{phase}.yaml').read_text()))
        assert cfg.actor.fsdp_config.fp32_master_native and cfg.actor.model.precision=='fp32'
        assert cfg.env.train.total_num_envs*cfg.env.train.rollout_epoch==256
        assert cfg.algorithm.group_size==8 and cfg.algorithm.advantage_mode=='bottle_stage_time'
        assert cfg.actor.model.model_path==p['model']==cfg.rollout.model.model_path
        cfg.algorithm.advantage_mode='trajectory'
        cfg.runner.resume_dir=None if phase=='formal' else str(OUT/cfg.runner.logger.experiment_name/'checkpoints/global_step_300')
        assert cfg.runner.logger.log_path==str(OUT) and cfg.runner.max_steps==300
        OmegaConf.save(cfg,NEW/f'config/{phase}.yaml')
    for rel in ('initial_evaluation.py','active-renderer.json','cpu-validation.json','geometry-cpu.json'):
        if (OLD/rel).is_file():copy(OLD/rel,NEW/rel)
    for d in OLD.glob('native-g[56]*'):
        if d.is_dir():
            for name in ('geometry-baseline.json','geometry-train-2.json'):
                if (d/name).exists():copy(d/name,NEW/d.name/name)
    proof=dict(time=time.time(),state='queued_after_visual_sft_and_50_task_evaluation',
        original_model=p['model'],resume=None,reward='terminal_success_1_failure_0',
        advantage='one trajectory-level GRPO advantage, masked after termination',
        source=str(source),source_reuses=str(source.resolve()),physical_gpus=[5,6],
        episodes_per_round=256,group_size=8,max_rounds=300,
        changes=['training_reward: bottle_stages -> binary','advantage_mode: bottle_stage_time -> trajectory'],
        unchanged=['FP32 master and Adam','learning rate 5e-6','2 update epochs','H50/M10/noise0.5','fixed32 evaluation'],
        visual_completion=str(B/'visual-evaluation-complete.json'))
    save(NEW/'prepared.json',proof);save(B/'terminal-grpo-queue.json',proof)
    return proof

def activate(collection=None, *, while_data_paused=False):
    if while_data_paused:
        hold=read(B/'DATA_CREATION_PAUSED.json')
        assert collection is None and read(NEW/'cpu-terminal-check.json')['passed']
        if (NEW/'handoff.json').exists():
            receipt=read(NEW/'handoff.json')
            assert 'data_creation_pause' in receipt and read(OWNER/'plan.json')['training_source']==str(NEW/'source')
            return receipt
        predecessor={'data_creation_pause': {'since':hold['paused_at'], 'reason':'start GRPO while data creation remains paused'}}
    elif collection is None:
        assert read(B/'terminal-grpo-queue.json').get('after') != 'collection'
        assert (B/'formal-complete.json').is_file()
        evaluation=read(B/'visual-evaluation-complete.json');assert evaluation['complete'] and evaluation['tasks']==50
        predecessor={'visual_evaluation':evaluation}
    else:
        assert read(B/'terminal-grpo-queue.json')['after']=='collection' and collection['episodes']==3200
        predecessor={'collection':collection}
    assert read(OWNER/'plan.json')['training_source']==str(OLD/'source')
    sys.path.insert(0,str(QUEUE/'ops'))
    from common import same,exact_signal
    with (QUEUE/'priority-handoff.lock').open('a') as a,INDEX.with_suffix('.continuation.lock').open('a') as b:
        fcntl.flock(a,fcntl.LOCK_EX);fcntl.flock(b,fcntl.LOCK_EX)
        identity=read(OWNER/'identity.json');gate=read(OWNER/'active-primary-gate.json')
        assert identity['uid']==os.getuid() and same(identity) and same(gate['identity'])
        policy=read(Path(gate['release']).parent/'primary-policy.json')
        assert policy['mode']=='retry_original'
        cmd=Path('/proc',str(identity['pid']),'cmdline').read_bytes()
        assert b'pair_owner.py' in cmd and os.fsencode(OWNER) in cmd
        ix=read(INDEX);assert all(ix['slots'][g]['owner']==str(OWNER) for g in ('5','6'))
        for rel in FIELDS:copy(OWNER/rel,NEW/'previous-head'/rel)
        changed=[]
        try:
            for rel in FIELDS:copy(NEW/rel,OWNER/rel);changed.append(rel)
            for g in ('5','6'):ix['slots'][g].update(source=str(NEW/'source'),run=str(OUT),total_target_steps=300)
            ix['updated']=time.time();save(INDEX,ix)
        except BaseException:
            for rel in reversed(changed):copy(NEW/'previous-head'/rel,OWNER/rel)
            raise
        save(NEW/'handoff.json',dict(time=time.time(),old_checkpoint=47,old_run=str(OLD),new_resume=None,
            previous_owner=identity,**predecessor))
        # The active owner cached the previous plan when it entered the visual
        # slot. The paused-data entry point reattaches the pair after it exits.
        exact_signal(identity,signal.SIGTERM)
    return dict(activated=True,time=time.time())

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['stage','activate','activate-while-data-paused']);a=p.parse_args()
    if a.mode=='activate-while-data-paused':
        from start_terminal_owner import start
        activate(while_data_paused=True)
        started=start()
        queue=read(B/'terminal-grpo-queue.json')
        queue.update(state='running_while_data_paused', after='data_creation_pause',
                     predecessor_receipt=str(NEW/'handoff.json'), run=str(OUT),
                     started=read(NEW/'started-while-data-paused.json')['time'])
        save(B/'terminal-grpo-queue.json',queue)
        save(B/'results/collection-first-status.json',dict(phase='data_creation_paused_grpo_running',
             time=time.time(),data_hold=str(B/'DATA_CREATION_PAUSED.json'),grpo_run=str(OUT)))
        print(json.dumps(started))
    else:
        print(json.dumps(stage() if a.mode=='stage' else activate()))
