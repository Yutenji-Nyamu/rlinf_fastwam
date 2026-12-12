"""Compare candidate operators inside one two-rank worker, restoring one checkpoint each time."""
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path
from statistics import median
import json
from unittest.mock import patch

import torch
import torch.distributed as dist
from omegaconf import OmegaConf, open_dict


@contextmanager
def forward_labels(worker):
    from transformers.models.gemma.modeling_gemma import GemmaRMSNorm
    from torch.profiler import record_function
    labels={}
    for name,m in worker.model.module.named_modules():
        suffix=name.rsplit('.',1)[-1]
        if suffix in {'q_proj','k_proj','v_proj','o_proj','up_proj','gate_proj','down_proj'}:
            labels[id(m)]=suffix
    linear=torch.nn.Linear.forward
    norm=GemmaRMSNorm.forward
    cat=torch.cat
    def tagged_linear(m,x):
        if id(m) not in labels:
            return linear(m,x)
        with record_function('slot37/'+labels[id(m)]):
            return linear(m,x)
    def tagged_norm(m,x,*args,**kwargs):
        key='vlm_norm' if m.dense is None and m.dim==2048 else 'other_norm'
        with record_function('slot37/'+key):
            return norm(m,x,*args,**kwargs)
    def tagged_cat(tensors,*args,**kwargs):
        dim=args[0] if args else kwargs.get('dim',0)
        if dim==2 and len(tensors)==2 and all(t.ndim==4 and t.shape[-1]==256 for t in tensors):
            with record_function('slot37/qkv_cat'):
                return cat(tensors,*args,**kwargs)
        return cat(tensors,*args,**kwargs)
    with patch.object(torch.nn.Linear,'forward',tagged_linear), patch.object(GemmaRMSNorm,'forward',tagged_norm),patch.object(torch,'cat',tagged_cat):
        yield


def compare_updates(worker, p, measure):
    from size_batch32_trial import shard_distance
    from size_slot2_hotspots import HITS
    root=Path(p.shared).parent/'driver'/'cases'
    root.mkdir(parents=True,exist_ok=True)
    report_file=root/'results.json'
    report=json.loads(report_file.read_bytes()) if report_file.exists() else {}
    failed=root/'failed.json'
    omitted=json.loads(failed.read_bytes()) if failed.exists() else {}
    rank=worker._rank
    only_projection=worker.cfg.actor.size_slot2_trial=='hotspot-qkv'
    baseline=worker.cfg.actor.size_slot2_attention_mode
    def summary(name):
        folder=root/name
        ref=root/'control'
        def rows(path):
            return [json.loads((path/f'rank-{r}.json').read_bytes()) for r in (0,1)]
        def shards(path):
            return [torch.load(path/f'numerics-rank-{r}.pt',map_location='cpu',weights_only=True) for r in (0,1)]
        rows0,rows1=rows(ref),rows(folder)
        start_ok=all(all(x[k]==y[k] for k in ('initial','raw','controlled_inputs')) for x,y in zip(rows0,rows1))
        assert start_ok, name
        metrics={}
        a,b=shards(ref),shards(folder)
        for k in ('gradient','delta'):
            d=shard_distance(a,b,k)
            metrics[k]={v:d[v] for v in ('elements','ref_nonzero','relative_l2','max_abs')}
        loss_delta=max(abs(x-y) for r,s in zip(rows0,rows1) for x,y in zip(r['checked_losses'],s['checked_losses']))
        times=list(map(max,zip(*(r['seconds'] for r in rows1))))
        return dict(seconds=times,median_s=median(times),peak_gib=[r['allocated_bytes']/2**30 for r in rows1],
                    exact=loss_delta==0 and all(d['max_abs']==0 and d['ref_nonzero'] for d in metrics.values()),
                    loss_max_abs=loss_delta,**metrics)
    memory_trial = (Path(p.shared)/'memory-trial').is_file()
    prefetch_trial = (Path(p.shared)/'prefetch-trial').is_file()
    def run(name, options=(), memory=None):
        if name in report or name in omitted:
            return
        dest=root/name;dest.mkdir(exist_ok=True)
        if rank==0:(root/'current.txt').write_text(name)
        cfg=OmegaConf.create(OmegaConf.to_container(p,resolve=True))
        cfg.output=str(dest);cfg.profile=False
        with open_dict(worker.cfg.actor):
            worker.cfg.actor.size_slot2_attention_mode='+'.join([baseline,*options]) + ('+soft' if memory=='ordered' else '')
        HITS.clear()
        if memory:
            if prefetch_trial:
                from size_slot2_prefetch_trial import experiment
            else:
                from size_slot2_memory_trial import experiment
            with experiment(worker, memory, HITS):
                measure(worker,cfg)
        else:
            measure(worker,cfg)
        (dest/f'hits-{rank}.json').write_text(json.dumps(HITS))
        dist.barrier()
        if rank==0:
            row=summary(name)
            row['hits']=[json.loads((dest/f'hits-{r}.json').read_bytes()) for r in (0,1)]
            keys={'cast':'scale_backward','soft':'soft_backward','exchange':'down_replayed','norm':'vlm_rms','pair':'joint_projection','gatef':'gate_forward'}
            row['active']=all(all(h.get(keys[o],0)>0 for o in options) for h in row['hits'])
            if memory:
                key = {"ready":"warm_fast","device3":"replayed","ordered":"ordered"}.get(memory,"bytes_back")
                if prefetch_trial:
                    key = "reached"
                row["active"] = all(h.get(key,0)>0 for h in row["hits"])
            report[name]=row
            report_file.write_text(json.dumps(report,indent=2))
        dist.barrier()

    options=('pair',) if only_projection else ('cast','soft','exchange','norm','gatef','pair')
    def wins(name):
        if name not in report:return False
        row=report[name]
        if not (row['active'] and row['exact']):
            return False
        return all(median(row['seconds'][i:i+4])<median(report[b]['seconds'][i:i+4])
                   for b in ('control','control-repeat') for i in (0,4))
    if memory_trial:
        if prefetch_trial:
            from size_slot2_prefetch_trial import compare
        else:
            from size_slot2_memory_trial import compare
        compare(worker,root,run,report,wins)
        return profile_update(worker,p,root,rank,baseline)
    run('control')
    for opt in options:
        run(opt,[opt])
    run('control-repeat')
    winners=[[o for o in options if wins(o)] if rank==0 else None]
    dist.broadcast_object_list(winners,src=0)
    singles=[]
    for opt in winners[0]:
        run('repeat-'+opt,[opt])
        if rank==0 and wins('repeat-'+opt):
            singles.append(opt)
    selection=[singles if rank==0 else None]
    dist.broadcast_object_list(selection,src=0)
    selected=selection[0]
    if len(selected)>1:
        run('combined',selected)
        run('combined-repeat',selected)
        if rank==0:
            best=min(selected,key=lambda o:report['repeat-'+o]['median_s'])
            if not all(wins(n) and report[n]['median_s']<report['repeat-'+best]['median_s']
                       for n in ('combined','combined-repeat')):
                selected=[best]
    if rank==0:
        (root/'selected.json').write_text(json.dumps(selected))
        (root/'current.txt').write_text('profile')
    if only_projection:
        return {'rank':rank,'tested':list(options)}
    profile_update(worker,p,root,rank,'fuse-score')
    return {'rank':rank, 'tested':list(options)}


def profile_update(worker,p,root,rank,mode):
    # One diagnostic update with module labels. Its timing is excluded from comparisons.
    from size_batch32_probe import run_update
    from torch.profiler import profile, ProfilerActivity
    with open_dict(worker.cfg.actor):
        worker.cfg.actor.size_slot2_attention_mode=mode
    raw=torch.load(Path(p.shared)/f'batch-0-rank-{rank}.pt',map_location='cpu',weights_only=False)
    shapes = (Path(p.shared)/'prefetch-trial').is_file()
    with forward_labels(worker), profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],
                                         record_shapes=shapes) as trace:
        run_update(worker,raw,41)
        torch.cuda.synchronize()
    trace.export_chrome_trace(str(root/f'forward-rank-{rank}.json.gz'))
    return {'rank':rank, 'profile':mode}
