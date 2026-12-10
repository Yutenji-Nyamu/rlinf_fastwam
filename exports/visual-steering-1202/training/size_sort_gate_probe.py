"""Paired complete B32 updates for two native-precision alternatives to GEGLU backward."""
from pathlib import Path
import json
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from size_step_boundary_trial import select,write
from size_vision_probe import measure as update
import size_sort_gate as gate

def measure(worker,probe):
    root=Path(probe.output);rank=worker._rank
    assert worker.cfg.actor.prompt_length==256 and worker.cfg.actor.size_prompt_recipe=='cspd-muon'
    assert len(worker.cfg.actor.size_saved_mlp_layers)==8 and worker.frame_features.shared is not None
    for i,modes in enumerate((('native','pair','full'),('full','pair','native'))):
        for mode in modes:
            folder=root/f'{i}-{mode}';folder.mkdir(exist_ok=True)
            args=OmegaConf.create(OmegaConf.to_container(probe,resolve=True));args.output=str(folder)
            old=worker.frame_features.warm_batches;calls=gate.calls
            torch.cuda.empty_cache()
            with gate.use_gate(worker,mode):update(worker,args)
            p=folder/f'rank-{rank}.json';row=json.loads(p.read_bytes())
            row['cache']['warm_batches']-=old;row['gate_calls']=gate.calls-calls
            if mode!='native' and not row['gate_calls']:raise RuntimeError('Gate was not active')
            free,_=torch.cuda.mem_get_info()
            row['free_gib']=(free+torch.cuda.memory_reserved()-torch.cuda.max_memory_reserved())/2**30
            write(p,row);dist.barrier()
            if rank==0:write(root/'progress.json',dict(wave=i,mode=mode))
    if rank==0:
        cases={}
        for n in ('pair','full'):
            r=select(root,n,['0-native','1-native'],['0-'+n,'1-'+n],4+probe.warmup+probe.steps)
            r['min_free_gib']=min(json.loads((root/f'{i}-{n}'/f'rank-{k}.json').read_bytes())['free_gib'] for i in (0,1) for k in (0,1))
            cases[n]=r
        write(root/'results.json',dict(cases=cases,winner=max((n for n,r in cases.items() if r['accepted'] and r['min_free_gib']>2),key=lambda n:cases[n]['gain'],default='native')))
    dist.barrier()
    return {'rank':rank}
