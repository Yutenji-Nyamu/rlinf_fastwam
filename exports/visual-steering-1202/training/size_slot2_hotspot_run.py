"""Run controlled slot-2 ablations, then publish the verified policy."""
import argparse,json
from pathlib import Path
from types import SimpleNamespace
from omegaconf import OmegaConf,open_dict
from size_batch32_trial import launch


def main():
    ap=argparse.ArgumentParser()
    for key in ('job','checkpoint','output','policy'):
        ap.add_argument('--'+key,type=Path,required=True)
    ap.add_argument('--qkv-only',action='store_true')
    ap.add_argument('--memory-trial',action='store_true')
    ap.add_argument('--prefetch-trial',action='store_true')
    args=ap.parse_args()
    if args.prefetch_trial:
        args.memory_trial=True
    cfg=OmegaConf.load(sorted(args.job.glob('launches/*/size_ranking.yaml'))[-1])
    baseline=cfg.actor.size_slot2_attention_mode
    assert baseline.split('+')[0]=='fuse-score' and cfg.actor.micro_batch_size==16
    with open_dict(cfg.actor):
        cfg.actor.size_slot2_trial='hotspot-qkv' if args.qkv_only else 'hotspot-suite'
    (args.output/'shared').mkdir(parents=True,exist_ok=True)
    if args.memory_trial:
        assert not args.qkv_only
        (args.output/'shared'/'memory-trial').touch()
        if args.prefetch_trial:
            assert 'ordered' in baseline
            (args.output/'shared'/'prefetch-trial').touch()
    run=SimpleNamespace(output=args.output,checkpoint=args.checkpoint,prompt_length=None,warmup=3,steps=8,profile=False)
    cases=args.output/'driver'/'cases'
    failed={}
    for attempt in range(7):
        name='driver' if attempt==0 else f'driver-retry-{attempt}'
        try:
            path,error=launch(run,cfg,6,16,layers=list(cfg.actor.size_retained_layers),case_name=name)
            if error:raise RuntimeError(str(error))
            break
        except RuntimeError as exc:
            active=(cases/'current.txt').read_text() if (cases/'current.txt').is_file() else ''
            if active in ('','control','control-repeat','profile') or active in failed:raise
            receipt=args.output/name/'outcome.json'
            if not receipt.is_file() or not json.loads(receipt.read_bytes()).get('cleanup_completed'):raise
            # A failed candidate can leave NCCL or FSDP in a partial update. Only
            # resume the other candidates in fresh workers after the driver cleanup.
            log=(args.output/name/'trial.log').read_text(errors='replace').splitlines()
            messages=[line[-350:] for line in log if 'Error:' in line or 'out of memory' in line]
            failed[active]={'reason':str(exc)[:500],'detail':messages[-4:]}
            (cases/'failed.json').write_text(json.dumps(failed,indent=2))
    else:raise RuntimeError("No completed comparison")
    selected=json.loads((cases/'selected.json').read_bytes())
    if selected and not args.memory_trial:
        policy=json.loads(args.policy.read_bytes())
        assert policy.get('slot2_attention_mode')==baseline
        policy['slot2_attention_mode']='+'.join([baseline,*selected])
        policy['hotspot_evidence']=str(cases/'results.json')
        temp=args.policy.with_suffix('.hotspot-next')
        temp.write_text(json.dumps(policy,indent=2));temp.replace(args.policy)
    print('selected',selected,flush=True)


if __name__=='__main__':
    main()
