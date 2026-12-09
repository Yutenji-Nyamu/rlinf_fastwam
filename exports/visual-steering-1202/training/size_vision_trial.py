"""Compare the native sorting recipe to warm frozen visual features on GPUs 5 and 6."""
import argparse
import json
from pathlib import Path
import statistics

from omegaconf import OmegaConf

from size_batch32_trial import launch
from size_pools import PoolWindows


def projected_coverage(cfg, start, steps):
    pools=json.loads(Path(cfg.data.size_manifest).read_bytes())
    sampler=PoolWindows(pools,{},cfg.actor.seed,start,start+steps)
    seen=[set(),set()]
    all_warm=0
    checkpoints={i for i in (500,1000,2000,5000,10000,steps) if i<=steps}
    rows=[]
    for step in range(1,steps+1):
        current=[set(),set()]
        for slot in range(32):
            _,row,frame,_=sampler.locate((step-1)*32+slot)
            current[slot%2].add((row['root'],row['offset']+frame))
        all_warm+=all(batch.issubset(history) for batch,history in zip(current,seen))
        for batch,history in zip(current,seen):
            history.update(batch)
        if step in checkpoints:
            rows.append(dict(steps=step, fully_cached_updates=all_warm, fraction=all_warm/step,
                             unique_frames_per_rank=[len(history) for history in seen]))
    return rows


def summarize(rows):
    if len(rows)!=2 or len(rows[0]['seconds'])!=len(rows[1]['seconds']):
        raise ValueError('Incomplete dual-rank timings')
    seconds=[max(pair) for pair in zip(*(r['seconds'] for r in rows))]
    return dict(windows_per_s=32*len(seconds)/sum(seconds), median_update_s=statistics.median(seconds),
                seconds=seconds, allocated_gib=[r['allocated_gib'] for r in rows],
                reserved_gib=[r['reserved_gib'] for r in rows],
                prime_seconds=[r.get('prime_seconds',0) for r in rows], cache=[r['cache'] for r in rows])


def verify(reports, warm_updates, prompt_length):
    differences=[]
    expected=sum(row["initial"]["elements"] for row in reports["baseline"])
    if expected<=0 or (prompt_length and expected!=prompt_length*3072):
        differences.append(["global","trainable_count",expected])
    for rank,(old,new) in enumerate(zip(reports['baseline'],reports['cached'],strict=True)):
        for key in ('initial','raw'):
            if old[key]!=new[key]:
                differences.append([rank,key])
        if len(old['checked'])!=2 or len(new['checked'])!=2:
            differences.append([rank,'missing_checked_update'])
            continue
        for i,(a,b) in enumerate(zip(old['checked'],new['checked'],strict=True)):
            for key in a.keys()|b.keys():
                if a.get(key)!=b.get(key):
                    differences.append([rank,i,key])
        cache=new['cache']
        if cache['disabled'] or cache['warm_batches']!=warm_updates:
            differences.append([rank,'coverage'])
    # FSDP may assign every element of a small prompt to one rank. Empty local shards are valid.
    for mode, rows in reports.items():
        for index in range(2):
            if any(len(row['checked'])<=index for row in rows):
                continue
            steps=[row['checked'][index] for row in rows]
            if sum(s['gradient']['elements'] for s in steps)!=expected:
                differences.append([mode,index,'global_gradient_count'])
            previous=[r['initial'] if index==0 else r['checked'][index-1]['updated'] for r in rows]
            if not any(s['updated']!=p for s,p in zip(steps,previous)):
                differences.append([mode,index,'no_parameter_update'])
    return differences


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--job',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,help='Existing complete matching checkpoint, including optimizer state')
    p.add_argument('--warmup',type=int,default=2)
    p.add_argument('--steps',type=int,default=6)
    p.add_argument('--cache-gib',type=float,default=144,help='CPU tensor storage limit per rank')
    p.add_argument('--coverage-steps',type=int,default=10000,help='Forecast native sampler hits over this many uninterrupted updates')
    args=p.parse_args()
    if args.warmup<2 or args.steps<3 or args.cache_gib<=0 or args.coverage_steps<1:
        p.error('Use at least 2 warm-ups, 3 measured updates and positive cache size')
    configs=sorted(args.job.glob('launches/*/size_ranking.yaml'))
    if not configs:
        p.error('No existing launch configuration')
    cfg=OmegaConf.load(configs[-1])
    if args.job.name=="prompt-task-32" and (args.job/"retain12-30000-40000.json").is_file():
        from size_prompt32_runtime import configure
        cfg.runner.max_steps=40000
        configure(cfg,args.job,args.output)
    if (cfg.actor.model.openpi.sft_image_augmentation or not cfg.data.get('size_manifest') or
        cfg.data.get('size_guided') or cfg.data.get('size_phase_clip') or
        not (cfg.actor.get('prompt_length') or cfg.actor.model.openpi.train_expert_only)):
        p.error('Expected clean, deterministic size-task action-expert or prompt supervision')
    if args.checkpoint:
        args.checkpoint=args.checkpoint.absolute()
        if not (args.checkpoint/'size_complete.json').is_file():
            p.error('Checkpoint must be a complete size-task save')
    args.profile=False
    args.prompt_length=None
    args.output=args.output.resolve()
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'shared').mkdir()
    cfg.actor.size_vision_trial_keys=True
    reports={}
    layers=list(cfg.actor.get('size_retained_layers',[]))
    # Scoped production resume/oom overrides point at the original run. The trial owns scratch only.
    for scoped_key in ('size_prompt32_fallback_resume','size_prompt32_oom_dir'):
        if scoped_key in cfg.actor:
            del cfg.actor[scoped_key]
    for name,limit in [('baseline',0),('cached',args.cache_gib)]:
        cfg.actor.size_vision_cache_gib=limit
        case, failure=launch(args,cfg,len(layers),16,layers=layers,case_name=name,probe_kind='vision')
        if failure:
            raise RuntimeError(f'{name} failed: {failure}')
        reports[name]=[json.loads((case/f'rank-{r}.json').read_text()) for r in range(2)]
    differences=verify(reports,2+args.warmup+args.steps,cfg.actor.get("prompt_length",0))
    report={name:summarize(rows) for name,rows in reports.items()}
    report.update(job=str(args.job), checkpoint=str(args.checkpoint) if args.checkpoint else None,
                  exact=not differences, differences=differences, warm_speedup=report['cached']['windows_per_s']/report['baseline']['windows_per_s'],
                  retention=layers, timed_steps=args.steps, global_batch=32, timed_batches='two fixed rank-local B16, repeated')
    base_step=int(args.checkpoint.name[12:]) if args.checkpoint and args.checkpoint.name.startswith('global_step_') else 0
    report['cold_start_sampler']=projected_coverage(cfg,base_step,args.coverage_steps)
    (args.output/'comparison.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()
