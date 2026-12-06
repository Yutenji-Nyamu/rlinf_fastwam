"""Check command-span round trips on recorded rollouts, and the real bottle boundary regression."""
import argparse
from collections import defaultdict
import copy
import json
from pathlib import Path
import random
import sys

BASE = Path('/data/chenyiteng/deployment-20261202/visual-steering56')
DATA = Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')


def read(path):
    return json.loads(path.read_text())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--module-dir',type=Path,default=BASE/'data')
    args=parser.parse_args()
    sys.path[:0]=[str(args.module_dir),str(BASE/'data'),str(BASE/'inference'),str(BASE/'rpent')]
    from robotwin50_annotate import align_recorded_bottle_grasp, prompt_frame_indices
    from recovery_execution import recorded_execution_evidence
    from robotwin50_language import validate_labels
    example=DATA/'natural-success-examples-1205'
    rel=Path('adjust_bottle/episode_000000.json')
    req=read(example/'requests'/rel)
    reviewed=read(example/'annotations'/rel)
    candidate=read(DATA/'regular-budget-probe-1206/annotations'/rel)
    original=copy.deepcopy(candidate)
    previous=candidate['segments'][0]['end_frame']
    align_recorded_bottle_grasp(candidate,req)
    validate_labels(candidate,'adjust_bottle',0,req['frame_count'])
    bounds=lambda label:[(s['start_frame'],s['end_frame']) for s in label['segments']]
    assert bounds(candidate)==bounds(reviewed)
    current=DATA/'collected-random-review-1206/natural_success-adjust_bottle-100001'
    current_request=current/'requests'/rel
    if current_request.is_file():
        from reuse_collected_reviews import same_inputs
        fresh=read(current_request)
        assert same_inputs(req,fresh)
        different=copy.deepcopy(fresh)
        different['execution_context']['recorded_policy_commands'][0]['instruction']+=' changed'
        assert not same_inputs(req,different)
        different=copy.deepcopy(fresh)
        different['frame_count']-=1
        assert not same_inputs(req,different)
    expert_case=copy.deepcopy(original)
    align_recorded_bottle_grasp(expert_case,{k:v for k,v in req.items() if k!='execution_context'})
    assert expert_case==original
    assert prompt_frame_indices([3,5,9])=={'native_frame_at_each_canonical_frame':[3,5,9]}
    assert prompt_frame_indices([8,9,10])=={'native_frame_equals_canonical_frame_plus':8}
    by_task=defaultdict(list)
    for path in sorted((DATA/'natural-rollouts').glob('*/seed-*/done.json')):
        row=read(path)
        if row['status']=='natural_success':
            by_task[row['task']].append(row)
    rng=random.Random(1206)
    samples=[]
    for task,rows in sorted(by_task.items()):
        item=rng.choice(rows)
        run=Path(item['policy_run'])
        records=[json.loads(line) for line in (run/'native_steps/policy/steps.jsonl').read_text().splitlines()]
        spans=recorded_execution_evidence(run,records).get('recorded_policy_commands',[])
        marked=0
        frames=0
        for span in spans:
            for frame in range(span['start_frame'],span['end_frame']+1):
                record=records[frame]
                instruction=record['instruction'].partition('\nCurrent instruction:')[2].strip() or record['instruction']
                assert instruction==span['instruction'] and record.get('requested_policy_guidance')==span['requested_guidance']
                frames+=1
                guide=span['requested_guidance'] or {}
                marked+=bool(guide.get('event_points') or guide.get('grasp_uv') or guide.get('release_uv'))
        assert frames==len([r for r in records if r['phase']=='policy' and r.get('instruction')])
        samples.append(dict(task=task,seed=item['seed'],actions=len(records),reconstructed_command_frames=frames,
                            frames_with_requested_points=marked,distinct_consecutive_commands=len(spans)))
    result=dict(bottle=dict(seed=100001,original_end=previous,confirmed_end=candidate['segments'][0]['end_frame'],
                            reviewed_end=reviewed['segments'][0]['end_frame'],frame_count=req['frame_count']),
                sample_seed=1206,one_success_per_available_task=samples,
                frames=sum(s['actions'] for s in samples),reconstructed=sum(s['reconstructed_command_frames'] for s in samples),
                with_requested_points=sum(s['frames_with_requested_points'] for s in samples),
                commands=sum(s['distinct_consecutive_commands'] for s in samples))
    print(json.dumps(result))


if __name__=='__main__':
    main()
