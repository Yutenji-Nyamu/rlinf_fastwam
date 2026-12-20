"""Bind a released bank, create training configs, or evaluate it in a fresh directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
SLOTS = {'task':'task','regrasp':'retry75','recenter':'placement75','prevent':'prevent113','reopen':'reopen113'}
INIT = {'retry75':'regrasp','placement75':'recenter','prevent113':'prevent'}
REV = 'e49e2ab6c11f07511573b67261bd129e88d0a416'


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf8')


def checked(src,key):
    p = src/'size_prompt.pt'
    ref = read(HERE/'training.json')[key]
    if hashlib.sha256(p.read_bytes()).hexdigest()!=ref['sha256']:
        raise ValueError(f'Wrong weight file for {key}')
    return p


def bind(args):
    from size_prompts import load_slot_bank, use_prompt_route, selected_pairs
    import torch
    src=args.package
    bank=read(src/'size_slots.json')
    assert set(bank['tables'])==set(SLOTS) and bank['scheduler']=='cabinet-joint113'
    bank['base_model']=str(args.base)
    for key,phase in SLOTS.items():
        ref=bank['tables'][key]
        assert ref==dict(checkpoint=key,table='task' if key=='task' else 'guide')
        p=checked(src/key,phase)
        dst=args.out/key
        meta=read(src/key/'size_policy.json')
        assert meta['step']==read(HERE/'training.json')[phase]['step']
        save(dst/'size_policy.json',dict(meta,base_model=str(args.base)))
        shutil.copyfile(p,dst/'size_prompt.pt')
    save(args.out/'size_slots.json',bank)
    net=torch.nn.Linear(1,1)
    net.pi05=True
    net.embed_prefix=net.embed_suffix=lambda *a:None
    load_slot_bank(net,args.out,bank)
    for k in SLOTS:
        route=[k,'task'] if k!='task' else [k]
        with use_prompt_route(route):
            assert len(list(selected_pairs(net)))==len(route)


def create_configs(args):
    from omegaconf import OmegaConf
    for key in read(HERE/'training.json'):
        manifest=args.inputs/key/'windows.json'
        pools=read(manifest)
        assert len(pools['raw'])==50
        roots={Path(v['root']).resolve() for v in pools['raw']}
        assert len(roots)==1
        tmpl=(HERE/'train'/f'{key}.yaml').read_text()
        for name,path in dict(PY=Path(sys.executable),WORK=args.work,JOBS=args.out/'jobs',
                              BASE=args.base,RAW=roots.pop()).items():
            tmpl=tmpl.replace('__'+name+'__',str(path))
        cfg=OmegaConf.create(tmpl)
        cfg.data.size_manifest=str(manifest)
        if key!='task':
            cfg.actor.frozen_prompt=str(checked(args.package/'task','task'))
        if key in INIT:
            parent=INIT[key]
            cfg.actor.size_initial_guide_from_task=str(checked(args.package/'parents'/parent,
                                                               'prevent75' if parent=='prevent' else parent))
        assert cfg.actor.global_batch_size==32 and cfg.actor.micro_batch_size==16 and cfg.runner.resume_dir is None
        dst=args.out/key/'size_ranking.yaml'
        dst.parent.mkdir(parents=True,exist_ok=True)
        OmegaConf.save(cfg,dst,resolve=True)
        print(key,cfg.runner.max_steps,cfg.actor.optim.total_training_steps)


def evaluate(args):
    from cabinet_train113 import workers, audit, q
    label='release128-27000'+q.CABINET_PROTOCOL
    assert Path(q.B).resolve()==args.work, 'Map size_runtime.B to this deployment before evaluation'
    assert read(q.instruction_file(label))['sha256']==read(HERE/'summary.json')['cohort']
    assert tuple(q.CARDS)==(5,6)
    bank=read(args.bank/'size_slots.json')
    assert bank['scheduler']=='cabinet-joint113' and set(bank['tables'])==set(SLOTS)
    for k,name in SLOTS.items():
        checked(args.bank/k,name)
        assert bank['tables'][k]['checkpoint']==k
    save(args.out/'capacity-A.json',{'chosen':48})
    with patch.multiple(q,OUT=args.out,EVALUATION=args.out/'eval',STATE=args.out/'state'),workers():
        if args.mode=='check':
            print('Original workers staged. No model or GPU started.')
            return
        result=q.evaluate(label,args.bank,'A','formal')
        report=audit(q.EVALUATION/label/'formal/A','cabinet-joint113')
        assert result['n']==192 and report['success']==result['success']
        save(args.out/'audit.json',report)
        print(json.dumps(report))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['bind','configs','check','evaluate'])
    for key in ('work','package','out','base','inputs','bank'):
        ap.add_argument('--'+key,type=lambda x:Path(x).resolve(),required=key in ('work','out'))
    args=ap.parse_args()
    sys.path[:0]=[str(args.work/p)for p in ('ops','training','inference','rlinf')]
    if args.mode in ('bind','configs'):
        if not args.package or not args.base or (args.mode=='configs' and not args.inputs):
            ap.error('Need --package and --base. configs also requires --inputs.')
        assert read(args.base/'conversion_manifest.json')['source_revision']==REV
        assert (args.base/'physical-intelligence/robotwin/norm_stats.json').is_file()
    elif not args.bank:
        ap.error('Need --bank produced by bind.')
    args.out.mkdir(parents=True,exist_ok=False)
    dict(bind=bind,configs=create_configs,check=evaluate,evaluate=evaluate)[args.mode](args)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Run without -O')
    main()
