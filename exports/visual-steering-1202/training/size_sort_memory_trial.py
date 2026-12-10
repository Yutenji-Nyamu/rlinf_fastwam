"""Benchmark host retention using real 256-row Muon data, checkpoint and optimizer."""
from functools import partial
import json
from pathlib import Path
from unittest.mock import patch

from omegaconf import OmegaConf, open_dict
from size_activation_policy import retain_joint_layers
from size_step_boundary_trial import select,write

ACTIVE=(0,1,4,6,7,10,13,16)
MODES={'gpu8':(ACTIVE,()),'host2':(ACTIVE,(3,9)),'gpu10':(ACTIVE+(3,9),()),'gpu12':(ACTIVE+(3,9,12,15),()),'host4':(ACTIVE,(3,9,12,15))}

def measure(worker, probe):
    import torch
    import torch.distributed as dist
    from size_vision_probe import measure as update
    from size_batch32_probe import disk_batch,run_update
    root=Path(probe.output);rank=worker._rank
    assert worker.cfg.actor.size_prompt_recipe=='cspd-muon' and worker.cfg.actor.prompt_length==256
    assert worker.frame_features.shared is not None and worker.cfg.actor.size_action_loss_only
    tested=[]
    for wave in (0,1):
        for name in (list(MODES) if not wave else list(reversed(tested))):
            if wave==0 and name=='gpu12':
                free=min(json.loads((root/'0-gpu10'/f'rank-{i}.json').read_bytes())['free_gib'] for i in (0,1))
                if free<4.4:continue
            if wave==0:tested.append(name)
            gpu,cpu=MODES[name];folder=root/f'{wave}-{name}';folder.mkdir(exist_ok=True)
            with open_dict(worker.cfg.actor):worker.cfg.actor.size_saved_mlp_layers=list(gpu)
            with patch('size_worker.retain_joint_layers',partial(retain_joint_layers,host_mlp_layers=cpu)):
                args=OmegaConf.create(OmegaConf.to_container(probe,resolve=True));args.output=str(folder)
                torch.cuda.empty_cache()
                from size_host_activation import STATS
                before=STATS.copy()
                old=worker.frame_features.warm_batches
                update(worker,args)
                f=folder/f'rank-{rank}.json';row=json.loads(f.read_bytes())
                row['cache']['warm_batches']-=old
                row['transfer_gib']={k:(v-before[k])/2**30 for k,v in STATS.items()}
                if cpu and min(row['transfer_gib'].values())<=0:raise ValueError('Missing measured host copies')
                free,_=torch.cuda.mem_get_info()
                row['free_gib']=(free+torch.cuda.memory_reserved()-torch.cuda.max_memory_reserved())/2**30
                write(f,row)
            dist.barrier()
            if rank==0:write(root/'progress.json',{'wave':wave,'case':name})
    if rank==0:
        cases={}
        for n in tested:
            if n=='gpu8':continue
            item=select(root,n,['0-gpu8','1-gpu8'],[f'0-{n}',f'1-{n}'],4+probe.warmup+probe.steps)
            item['free_gib']=min(json.loads((root/f'{wave}-{n}'/f'rank-{r}.json').read_bytes())['free_gib'] for wave in (0,1) for r in (0,1))
            cases[n]=item
        write(root/'results.json',dict(cases=cases,tested=tested,reference='gpu8',winner=max((k for k in cases if cases[k]['accepted'] and cases[k]['free_gib']>2),key=lambda k:cases[k]['gain'],default='gpu8')))
    dist.barrier()
    with open_dict(worker.cfg.actor):worker.cfg.actor.size_saved_mlp_layers=list(ACTIVE)
    batch=disk_batch(worker,Path(probe.shared)/f'batch-0-rank-{rank}.pt',with_keys=True)
    from torch.profiler import profile,ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],record_shapes=True) as prof:
        run_update(worker,batch,71)
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(root/f'actual-256-rank-{rank}.json.gz'))
    return {'rank':rank}
