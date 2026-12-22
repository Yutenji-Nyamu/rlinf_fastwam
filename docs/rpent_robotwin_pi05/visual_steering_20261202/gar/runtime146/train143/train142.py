"""Check from CPU, run the B32 probe, or resume the isolated 50k one-step GAR job."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from omegaconf import OmegaConf, open_dict

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[3]
TRAIN=BASE/'training'
RUNTIME=BASE/'rlinf'
PY=tuple(map(str,(HERE,TRAIN,RUNTIME,BASE/'ops',RUNTIME/'docs/rpent_robotwin_pi05/visual_steering_20261202/gar')))
sys.path[:0]=PY
ENV=dict(os.environ,PYTHONPATH=os.pathsep.join(PY),JAX_PLATFORMS='cpu',XLA_PYTHON_CLIENT_PREALLOCATE='false',
         RLINF_CODE_WORKING_DIR=str(RUNTIME),RLINF_PATH_ENV_MERGE_MODE='override')
os.environ.update(ENV)
JOB='gar143-one'
READ=lambda p:json.loads(p.read_bytes())


def fixed(path,content):
    if not path.exists():
        tmp=path.with_suffix('.new')
        tmp.write_text(content)
        tmp.replace(path)
    if path.read_text()!=content:
        raise ValueError(f'Existing recipe or data differ at {path}')


def prepare(mode):
    from train142_data import manifest
    anchor=READ(HERE.parent/'finished.json')
    raw=Path(anchor['raw'])
    jobs=raw.parents[2]
    old=jobs/'gar117-guided'
    cfg=OmegaConf.load(max(old.glob('launches/*/size_ranking.yaml')))
    a=cfg.actor
    assert a.gar_parent==str(raw) and raw.name=='global_step_50000'
    assert cfg.runner.max_steps==50000 and cfg.runner.save_interval==500
    assert a.global_batch_size==32 and a.micro_batch_size==16 and a.optim.lr==2.5e-5
    assert a.gar_shared130 and a.size_shared_vision and a.gar_prefix125=='cache_full'
    assert len(a.size_retained_layers)==12 and cfg.data.size_phase_clip
    assert str(cfg.cluster.component_placement.actor.placement)=='5,6'
    group,=cfg.cluster.node_groups
    env,=group.env_configs
    setting,=[r for r in env.env_vars if 'PYTHONPATH' in r]
    setting.PYTHONPATH=os.pathsep.join(PY)
    data,key,new_key=manifest(jobs)
    file=HERE/'mix143.json'
    fixed(file,data)
    probe=mode=='probe'
    root=HERE/'trials'/str(time.time_ns()) if probe else jobs
    name='probe143' if probe else JOB
    cfg.runner.logger.log_path=str(root)
    cfg.runner.logger.experiment_name=name
    cfg.runner.resume_dir=None
    if probe:
        cfg.runner.max_steps=12
        cfg.runner.save_interval=-1
    a.group_name='One143'
    with open_dict(a):
        a.recovery_key142=key
        a.addition143=new_key
        a.mix142=str(file)
    return root/name,cfg


def probe_passed(job):
    rows=[READ(job/f'train143-{rank}.json') for rank in range(2)]
    update=[READ(job/f'update-rank-{rank}.json') for rank in range(2)]
    assert all(r['step']==12 and r['raw']>0 and r['recovery']>r['added']>0 and
               r['raw']+r['recovery']==sum(r['hist'])==192 and
               len(r['loss'])==12 and all(map(math.isfinite,r['loss'])) and
               r['cache']['conflicts']==0 and not r['cache']['error'] for r in rows)
    assert max(r.get('expert',0) for r in update)>0 and max(r.get('marker',0) for r in update)>0
    receipt=dict(job=str(job),rows=rows,updates=update)
    path=HERE/'passed143.json'
    path.with_suffix('.tmp').write_text(json.dumps(receipt))
    path.with_suffix('.tmp').replace(path)


def main(mode):
    assert mode in ('check','probe','run') and __debug__
    job,cfg=prepare(mode)
    if mode=='check':
        from train142_check import run,backward
        batch=run(cfg)
        if '--backward' in sys.argv:
            backward(cfg,batch)
        return
    assert os.environ['CUDA_VISIBLE_DEVICES']=='5,6'
    recipe=dict(name=job.name,steps=cfg.runner.max_steps,save=cfg.runner.save_interval,
                parent=cfg.actor.gar_parent,policy='one_step_all_valid_v1',
                data=cfg.actor.recovery_key142,addition=cfg.actor.addition143,batch=32,micro=16,seed=cfg.actor.seed,
                optimizer=OmegaConf.to_container(cfg.actor.optim),
                candidates=[50000,'lowest_distinct_500',45000],retained=list(cfg.actor.gar_keep))
    job.mkdir(exist_ok=True,parents=True)
    fixed(job/'recipe.json',json.dumps(recipe,indent=2))
    launch=job/'launches'/str(time.time_ns())
    launch.mkdir(parents=True)
    src=(TRAIN/'size_entry.py').read_text()
    assert src.count('from size_worker import SizeWorker')==1
    (launch/'size_entry.py').write_text(src.replace('from size_worker import SizeWorker',
                                                   'from train142_worker import One143 as SizeWorker'))
    driver=launch/'acceptance_driver.py'
    driver.write_bytes((TRAIN/driver.name).read_bytes())
    OmegaConf.save(cfg,launch/'size_ranking.yaml')
    cmd=[sys.executable,'-Bu',str(driver),'--config-dir',str(launch),'--config-name','size_ranking',
         '--runtime',str(RUNTIME),'--receipt-dir',str(launch),'--namespace','VisualSteeringSftOne143']
    print(time.ctime(),mode,launch,flush=True)
    with (launch/'driver.log').open('xb') as log:
        proc=subprocess.Popen(cmd,cwd=BASE,env=ENV,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        try:
            rc=proc.wait(timeout=420 if mode=='probe' else None)
        except subprocess.TimeoutExpired:
            proc.terminate()
            rc=proc.wait(timeout=155)
    outcome=READ(launch/'outcome.json')
    if rc or not outcome['cleanup_completed']:
        raise RuntimeError(f'Check outcome and log at {launch}, rc={rc}')
    if mode=='probe':
        probe_passed(job)
    else:
        assert READ(job/'retention118.json')['latest']==50000
    print(time.ctime(),mode,'complete',flush=True)


if __name__=='__main__':
    main(sys.argv[1])
