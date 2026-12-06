"""Reproduce two individually reviewed stack annotations from real simulator evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
from random_collected_review import BASE, OUT, read

sys.path.insert(0, str(BASE / 'data'))
from build_visual_pair import HEAD, decode_image, prepare_source, write_json
from review_versions import VERSION, expected_render_review, review_is_current
from robotwin50_guidance import shared_renderer
from robotwin50_language import validate_labels
from robotwin50_pipeline import episode_data, frame_geometry


def reviewed_plan(task):
    if task == 'stack_bowls_three':
        return [
            ('right', 56, 129, 'the far-right bowl by its outer rim', 'the open area in the middle of the table as the base',
             ('actor', 150, 'bowl1', 'functional:0'), None),
            ('right', 189, 253, 'the remaining middle bowl by its right rim', 'the center of the first bowl',
             ('image', 150, 344, 294), (0, 520, 231)),
            ('left', 351, 429, 'the remaining left bowl by its left rim', 'the open center of the two nested bowls',
             ('image', 308, 341, 277), (0, 35, 170)),
        ]
    return [
        ('right', 58, 130, 'the red block', 'the open area at the center of the table as the base',
         ('actor', 180, 'block1', 'functional:0'), None),
        ('left', 211, 279, 'the green block', 'the center of the red block’s top face',
         ('actor', 180, 'block1', 'target:0'), None),
        ('left', 346, 416, 'the blue block', 'the center of the green block’s top face',
         ('actor', 300, 'block2', 'target:0'), None),
    ]


def image_point(arm, role, reference, x, y, width, height, description):
    return dict(arm=arm, semantic_role=role, reference_frame=reference,
                uv_normalized=[x/(width-1), y/(height-1)], description=description,
                coordinate_source='reviewed_destination_surface' if role=='target' else 'reviewed_manipulated_part')


def prepare(task, seed, approve):
    case = OUT / f'natural_success-{task}-{seed}'
    rel = Path(task) / 'episode_000000.json'
    req = read(case / 'requests' / rel)
    cfg = read(case / 'source_manifest.json')['sources'][0]
    candidate = case / 'desktop-review-1206'
    candidate.mkdir(exist_ok=True)
    label_file, receipt_file = case/'annotations'/rel, case/'target-review-1205'/rel
    if label_file.exists() and receipt_file.exists() and review_is_current(read(receipt_file),read(label_file),cfg):
        print('Already reviewed', task); return
    if approve:
        label = read(candidate/'label.json'); summary = read(candidate/'preview.json')
        assert hashlib.sha256((candidate/'preview.jpg').read_bytes()).hexdigest() == summary['preview_sha256']
        assert hashlib.sha256((candidate/'label.json').read_bytes()).hexdigest() == summary['label_sha256']
        validate_labels(label,task,0,req['frame_count'])
        for path,name in ((label_file,'previous-label.json'),(receipt_file,'previous-point-review.json')):
            if path.is_file() and not (candidate/name).exists():shutil.copyfile(path,candidate/name)
        receipt = dict(task=task, episode=0, status='reviewed', version=VERSION,
                       render_review=expected_render_review(cfg), method='desktop_codex_review_of_raw_and_rendered_frames',
                       time=time.time(), **summary)
        write_json(label_file,label);write_json(receipt_file,receipt)
        print(json.dumps(dict(task=task,frames=req['frame_count'],stages=len(label['segments']),review=receipt['method']))); return
    source=prepare_source(cfg)
    _, table, _, _, native, _ = episode_data(cfg,source,0)
    plan=reviewed_plan(task);expected=[(arm,kind,i) for arm,grasp,release,*_ in plan for kind,i in [('close',grasp),('open',release)]]
    assert expected == [(v['arm'],v['kind'],v['native_frame']) for v in req['recorded_gripper_transitions']]
    assert list(native['indices']) == list(range(req['frame_count']))
    first=decode_image(table[HEAD][0].as_py(),source['root']); h,w=first.shape[:2]
    assert (h,w)==(480,640)
    segments=[]; start=0; ticks={0,req['frame_count']-1}
    with np.load(req['native_hdf5'],allow_pickle=False) as raw:
        for arm,grasp,release,obj,goal,destination,source_uv in plan:
            kind,ref,a,b=destination; ticks.update([start,grasp,grasp+1,(grasp+release)//2,release,ref]);
            for acquiring,lo,hi in [(True,start,grasp),(False,grasp+1,release)]:
                instruction = (f'Use the {arm} gripper to grasp {obj}.' if acquiring else
                               f'Carry {obj.split(" by ")[0]} upright with the {arm} arm to {goal}. Lower it and release it once supported.')
                phase='approach_and_grasp' if acquiring else 'transport_and_place'
                seg=dict(start_frame=lo,end_frame=hi,subtask_id=f'step_{len(segments)}',semantic_phase=phase,
                         instruction=instruction,arms=[arm],physical_phase=None,point_contract=VERSION,
                         point_visibility={arm:dict(source=acquiring,target=True)},
                         verified_events=[dict(arm=arm,kind='grasp' if acquiring else 'release',native_frame=hi)],operation_points=[],spatial_targets=[])
                if kind=='actor':
                    xyz=json.loads(str(raw['scene_points_json'][ref]))[a]['points'][b]
                    seg['spatial_targets'].append(dict(arm=arm,native_frame=ref,world_xyz=xyz,point_id=a+'/'+b,
                        coordinate_source='recorded_sim_actor_functional_point',description=goal))
                else:
                    seg['operation_points'].append(image_point(arm,'target',ref,a,b,w,h,goal))
                if acquiring and source_uv:
                    seg['operation_points'].append(image_point(arm,'source',*source_uv,w,h,obj))
                segments.append(seg)
            start=release+1
    segments.append(dict(start_frame=start,end_frame=req['frame_count']-1,subtask_id='settle',semantic_phase='completion',
                         physical_phase=None,arms=[],verified_events=[],operation_points=[],spatial_targets=[],point_contract=VERSION,
                         instruction='Keep both grippers clear while the completed stack settles.'))
    ticks.update([start]); ticks=sorted(ticks)
    label=dict(task=task,episode_index=0,segments=segments,visual_review_version=VERSION,point_semantics='source-disc_target-cross-v4',
               provenance=dict(method='desktop_codex_adjudication_with_native_events_actor_geometry_and_head_frames',
                               annotator='controlling desktop Codex session',source_url=req['expert_source_url'],
                               source_sha256=req['expert_source_sha256'],evidence_frames=ticks))
    validate_labels(label,task,0,len(table)); write_json(candidate/'label.json',label)
    tile_w,tile_h=202,169
    sheet=Image.new('RGB',(tile_w*5,tile_h*((len(ticks)+4)//5)),'white');draw=ImageDraw.Draw(sheet)
    for i,f in enumerate(ticks):
        rgb=decode_image(table[HEAD][f].as_py(),source['root']); seg=next(x for x in segments if x['start_frame']<=f<=x['end_frame'])
        guidance=frame_geometry(native,f,seg,rgb,segments);im=Image.fromarray(shared_renderer().render_guidance(rgb,guidance))
        im.thumbnail((200,150));x,y=(i%5)*tile_w,(i//5)*tile_h;sheet.paste(im,(x,y));draw.text((x+3,y+151),f'{f} {seg["semantic_phase"]}',fill='black')
    sheet.save(candidate/'preview.jpg',quality=91)
    summary=dict(evidence_frames=ticks, label_sha256=hashlib.sha256((candidate/'label.json').read_bytes()).hexdigest(),
                 preview_sha256=hashlib.sha256((candidate/'preview.jpg').read_bytes()).hexdigest())
    write_json(candidate/'preview.json',summary);print(task,len(ticks),flush=True)


if __name__=='__main__':
    args=argparse.ArgumentParser();args.add_argument('--approve-inspected',action='store_true');args=args.parse_args()
    for task,seed in [('stack_bowls_three',100051),('stack_blocks_three',100006)]:
        prepare(task,seed,args.approve_inspected)
