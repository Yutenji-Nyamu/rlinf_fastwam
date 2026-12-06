"""Reuse a reviewed rollout when its recorded run, phase and annotation inputs match."""
import argparse
import json
from pathlib import Path
import shutil

from build_visual_pair import write_json
from review_versions import review_is_current
from robotwin50_language import validate_labels


def read(path):
    return json.loads(path.read_bytes())


def input_evidence(request):
    locations={'episode_index','canonical_parquet','native_hdf5','keyframe_sheet'}
    return {key:value for key,value in request.items() if key not in locations}

def same_inputs(original, target):
    before,after=input_evidence(original),input_evidence(target)
    if before==after:
        return True
    old=dict(before.pop('execution_context',{}))
    new=after.pop('execution_context',{})
    added=set(new)-set(old)
    if (before!=after or not added or added-{'policy_head_wh','recorded_policy_commands'}
            or old.get('phase')!='policy' or any(new.get(k)!=v for k,v in old.items())):
        return False
    # Earlier requests lacked the command spans and original camera size. Recover
    # both from the same executed run before deciding whether the prior review fits.
    from recovery_execution import recorded_execution_evidence, terminal_attempt
    run=Path(old['source_run'])
    steps=run/'native_steps/policy'
    records,_=terminal_attempt([json.loads(line) for line in (steps/'steps.jsonl').read_text().splitlines()])
    if len(records)!=before['frame_count']:
        return False
    if 'recorded_policy_commands' in added:
        old['recorded_policy_commands']=recorded_execution_evidence(run,records).get('recorded_policy_commands')
    if 'policy_head_wh' in added:
        import numpy as np
        with np.load(steps/records[0]['arrays'],allow_pickle=False) as arrays:
            h,w=arrays['head'].shape[:2]
        old['policy_head_wh']=[w,h]
    return old==new


def reuse(root, cache, *, showcases_only=False):
    manifest=read(root/'source_manifest.json')
    configs={s['name']:s for s in manifest['sources']}
    slots={(v['task'],v['source_run'],v['phase']):v['episode_index'] for v in manifest['lineage']}
    reused=0
    priors=sorted(cache.parent.glob('natural-*-examples-*/source_manifest.json'))
    if not showcases_only:
        priors.extend(f.parent/'source_manifest.json' for f in sorted(cache.glob('*/finished.json')))
    for prior_manifest in priors:
        prior=prior_manifest.parent
        if prior==root:
            continue
        for old in read(prior_manifest)['lineage']:
            task=old['task']
            slot=slots.get((task,old['source_run'],old['phase']))
            if slot is None:continue
            src=Path(task)/f"episode_{old['episode_index']:06d}.json"
            dst=Path(task)/f'episode_{slot:06d}.json'
            dest_label=root/'annotations'/dst
            dest_receipt=root/'target-review-1205'/dst
            if dest_label.is_file() and dest_receipt.is_file() and review_is_current(read(dest_receipt),read(dest_label),configs[task]):
                continue
            if not (prior/'annotations'/src).is_file() or not (prior/'target-review-1205'/src).is_file():
                continue
            target=read(root/'requests'/dst)
            original=read(prior/'requests'/src)
            if not same_inputs(original,target):continue
            if Path(original['keyframe_sheet']).read_bytes()!=Path(target['keyframe_sheet']).read_bytes():continue
            label=read(prior/'annotations'/src)
            receipt=read(prior/'target-review-1205'/src)
            if not review_is_current(receipt,label,configs[task]):continue
            label['episode_index']=slot
            validate_labels(label,task,slot,target['frame_count'])
            receipt.update(episode=slot,reused_review=str(prior/'target-review-1205'/src))
            for previous in (dest_label,dest_receipt):
                if previous.exists():
                    backup=root/'revision-history/before-collected-reuse'/previous.relative_to(root)
                    if not backup.exists():
                        backup.parent.mkdir(parents=True,exist_ok=True)
                        shutil.copyfile(previous,backup)
            write_json(dest_label,label)
            write_json(dest_receipt,receipt)
            reused+=1
    return reused


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('cache',type=Path)
    parser.add_argument('--showcases-only',action='store_true')
    args=parser.parse_args()
    print(json.dumps({'reused':reuse(args.root,args.cache,showcases_only=args.showcases_only)}))
