"""Reuse a reviewed rollout when its recorded run, phase and annotation inputs match."""
import argparse
import json
from pathlib import Path

from build_visual_pair import write_json
from review_versions import review_is_current
from robotwin50_language import validate_labels


def read(path):
    return json.loads(path.read_bytes())


def input_evidence(request):
    locations={'episode_index','canonical_parquet','native_hdf5','keyframe_sheet'}
    return {key:value for key,value in request.items() if key not in locations}


def reuse(root, cache):
    manifest=read(root/'source_manifest.json')
    configs={s['name']:s for s in manifest['sources']}
    slots={(v['task'],v['source_run'],v['phase']):v['episode_index'] for v in manifest['lineage']}
    reused=0
    for finished in sorted(cache.glob('*/finished.json')):
        prior=finished.parent
        for old in read(prior/'source_manifest.json')['lineage']:
            task=old['task']
            slot=slots.get((task,old['source_run'],old['phase']))
            if slot is None:continue
            src=Path(task)/f"episode_{old['episode_index']:06d}.json"
            dst=Path(task)/f'episode_{slot:06d}.json'
            dest_label=root/'annotations'/dst
            if dest_label.exists():continue
            target=read(root/'requests'/dst)
            original=read(prior/'requests'/src)
            if input_evidence(original)!=input_evidence(target):continue
            if Path(original['keyframe_sheet']).read_bytes()!=Path(target['keyframe_sheet']).read_bytes():continue
            label=read(prior/'annotations'/src)
            receipt=read(prior/'target-review-1205'/src)
            if not review_is_current(receipt,label,configs[task]):continue
            label['episode_index']=slot
            validate_labels(label,task,slot,target['frame_count'])
            receipt.update(episode=slot,reused_review=str(prior/'target-review-1205'/src))
            write_json(dest_label,label)
            write_json(root/'target-review-1205'/dst,receipt)
            reused+=1
    return reused


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('cache',type=Path)
    args=parser.parse_args()
    print(json.dumps({'reused':reuse(args.root,args.cache)}))
