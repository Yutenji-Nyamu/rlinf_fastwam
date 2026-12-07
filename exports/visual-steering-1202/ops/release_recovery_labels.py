"""Export cached expert-format labels and reproducible labels from the recorded recovery."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import gzip
import json
from pathlib import Path
import sys
import numpy as np

from package_recovery_snapshot import BASE, DATA, STAGE, dump, freeze, phase_rows, read
sys.path[:0]=[str(BASE/'data'),str(BASE/'inference')]
from robotwin50_native import project_path
from recovery_execution import executed_tool_spans
from visual_guidance import normalize_guidance, guidance_language_hint

# Normalized picks on stationary button/pad faces from the captured intervention
# and unobscured comparison frames. Coordinates below are in the 240x180 review view.
# Other targets use the installed task's named geometry or the observed final object.
FIXED_SUBJECTS={
 'click_alarmclock':{100023:(205,132),100038:(61,116)},
 'click_bell':{100035:(171,99),100052:(190,111)},
 'stamp_seal':{100013:(211,79),100014:(183,78),100027:(88,107),100035:(222,100),100044:(219,106)},
 'turn_switch':{100001:(136,51),100014:(218,63),100017:(150,67),100034:(174,63),100053:(109,65),100060:(101,55)}
}
ARM=('left','right')


def guidance(points,shape):
    return normalize_guidance({'schema':'gr00t2-points-v1','event_points':points},shape)


def reviewed(root,task,seed,record,frames):
    import pyarrow.parquet as pq
    from expert_release import public_label
    from review_versions import review_is_current
    from robotwin50_language import validate_labels
    from robotwin50_native import load_native
    from robotwin50_pipeline import frame_geometry
    import hashlib
    cfg=read(root/'source_manifest.json')['sources'][0]
    annotation=root/'annotations'/task/'episode_000000.json'; label=read(annotation)
    review=read(root/'target-review-1205'/task/'episode_000000.json')
    if not review_is_current(review,label,cfg) or record.get('label_sha256') not in (None,hashlib.sha256(annotation.read_bytes()).hexdigest()):
        raise ValueError(f'{task}/{seed}: stale review')
    source=Path(cfg['canonical_root']); sourceinfo=read(source/'meta/info.json')
    _,height,width=sourceinfo['features']['observation.images.cam_high']['shape']
    joint=root/record.get('joint_directory','joint')/'labels/episode_000000.jsonl'
    if joint.is_file():
        output=[json.loads(v) for v in joint.open()]
    else:
        tab=pq.read_table(source/'data/chunk-000/episode_000000.parquet',columns=['observation.state','action','task_index'])
        native=load_native(cfg,0,*[np.asarray(tab[c].to_pylist(),np.float32) for c in ('observation.state','action')])
        titles={q['task_index']:q['task'] for q in map(json.loads,(source/'meta/tasks.jsonl').open())}
        shape=np.empty((height,width,3),np.uint8);segments=validate_labels(label,task,0,len(tab));output=[]
        for st in segments:
            for i in range(st['start_frame'],st['end_frame']+1):
                g=frame_geometry(native,i,st,shape,segments)
                text=' '.join(q for q in (st['instruction'],guidance_language_hint(g)) if q)
                output.append(dict(frame_index=i,original_instruction=titles[tab['task_index'][i].as_py()],
                                   instruction=text,subtask_id=st['subtask_id'],semantic_phase=st.get('semantic_phase'),guidance=g))
    if len(output)!=frames or any(r['frame_index']!=i for i,r in enumerate(output)):raise ValueError((task,seed,'review alignment'))
    return [width,height],output,public_label(label)


def load_motion(run,records):
    motions=[]
    for n,row in enumerate(records):
        with np.load(run/'native_steps'/row['phase']/row['arrays'],allow_pickle=False) as a:
            scene=json.loads(a['scene_points_json'].tobytes()) if 'scene_points_json' in a else {}
            if n==0:shape=tuple(a['head'].shape)
            motions.append(dict(scene=scene,q=a['qpos_target14'],after=a['after_qpos_target14'],
                                tcp={arm:a[arm+'_tcp_pose'][:3] for arm in ARM},
                                intrinsic=a['head_intrinsic_cv'],extrinsic=a['head_extrinsic_cv']))
    return motions,shape


def point(scene,actor,field='pose'):
    obj=scene.get(actor,{})
    return obj.get('pose_wxyz',[])[:3] if field=='pose' else obj.get('points',{}).get(field)


def task_target(task,seed,arm,i,motion,entry,shape):
    m=motion[i]; sc=m['scene']
    def ref(actor,field='pose',source=None):
        value=point(sc,actor,field)
        if value is None or not len(value):
            value=point(entry,actor,field)
        return (value,source or f'{actor}.{field}')
    xyz=None; origin=None
    if task=='move_stapler_pad':xyz,origin=ref('pad')
    elif task=='move_pillbottle_pad':xyz,origin=ref('pad','functional:1')
    elif task=='move_can_pot':
        base,origin=ref('pot')
        if base:xyz=[base[0]+(-.18 if arm=='left' else .18),base[1],.741];origin='task pot side placement'
    elif task in ('place_a2b_left','place_a2b_right'):
        base,_=ref('target_object')
        if base:xyz=[base[0]+(-.13 if task.endswith('left') else .13),base[1],base[2]];origin='task relative placement'
    elif task=='place_bread_basket':xyz,origin=ref('breadbasket','functional:0')
    elif task=='place_bread_skillet':xyz,origin=ref('skillet','functional:0')
    elif task=='hanging_mug':xyz,origin=ref('rack','functional:0')
    elif task=='scan_object':xyz,origin=ref('object','functional:1')
    elif task=='move_playingcard_away':xyz,origin=point(motion[-1]['scene'],'playingcards'),'observed displaced card position'
    elif task=='open_laptop':
        xyz,origin=ref('laptop','contact:1','named opening contact used by successful program')
    elif task=='stack_blocks_three':
        centers=[point(sc,k) for k in ('block1','block2','block3')]
        if all(p is not None and len(p)==3 for p in centers):
            support,held=sorted(centers,key=lambda p:p[2])[-2:]
            xyz=[support[0],support[1],(support[2]+held[2])/2];origin='top of supporting middle block'
    if xyz is not None and len(xyz):
        uv=project_path(np.asarray([xyz]),m['intrinsic'],m['extrinsic'],shape,keep_outside=True)[0]
    else:
        anchor=FIXED_SUBJECTS.get(task,{}).get(seed)
        if anchor:
            uv=[anchor[0]*shape[1]/240,anchor[1]*shape[0]/180];origin='visual review of stationary receiver'
        else:
            return None
    if uv is None:return None
    return dict(arm=arm,kind='target',uv=uv,coordinate_source=origin)


def derived(item,run,prefix,teacher):
    from recovery_execution import terminal_attempt
    rows,_=terminal_attempt(phase_rows(Path(item['case'])/'policy','policy'))
    original={r['before_action_count']:r for r in rows}
    motions,shape=load_motion(run,teacher)
    q=np.asarray([m['q'] for m in motions]+[motions[-1]['after']])
    travel=np.abs(np.diff(q,axis=0)).sum(axis=0)
    arm=ARM[int(travel[7:13].sum()>travel[:6].sum())]
    task,seed=item['task'],item['seed']
    entry=read(run/'expert-scene.json') if (run/'expert-scene.json').is_file() else {}
    # These two held-object tasks have distinct support and active hands.
    if task in ('scan_object','place_bread_skillet'):
        active_obj='scanner' if task=='scan_object' else 'bread'
        at=point(motions[0]['scene'],active_obj)
        if at:
            arm=min(ARM,key=lambda a:np.linalg.norm(motions[0]['tcp'][a]-at))
    idx=6 if arm=='left' else 13
    closed=q[:,idx]<=.5
    closing=np.flatnonzero(~closed[:-1]&closed[1:]); opening=np.flatnonzero(closed[:-1]&~closed[1:])
    objects={'move_can_pot':'can','move_stapler_pad':'stapler','move_pillbottle_pad':'pillbottle','move_playingcard_away':'playingcards',
             'place_a2b_left':'object','place_a2b_right':'object','hanging_mug':'mug','place_bread_skillet':'bread'}
    # Infer a grasp source only for a recorded closure close to the named manipulated object.
    grips={}
    for c in closing:
        at=(point(entry,'laptop','contact:0') if task=='open_laptop' else point(motions[c]['scene'],objects.get(task,'')))
        if at and np.linalg.norm(motions[c]['tcp'][arm]-at)<.09:
            grips[int(c)]=at if task=='open_laptop' else motions[c]['tcp'][arm]
    result=read(run/'teacher-program-result.json') if (run/'teacher-program-result.json').is_file() else {}
    try:sp=executed_tool_spans(result,len(prefix))
    except (AttributeError,KeyError,TypeError,ValueError):sp={}
    verified_spans=sp.get('executed_tool_spans',[]) if sp.get('recorded_tool_actions')==len(teacher) else []
    stage_names={}
    for s in verified_spans:
        for i in range(s['start_frame'],s['end_frame']+1):stage_names[i]=s['action']
    output=[]
    for i,r in enumerate(prefix):
        data=original[r['before_action_count']]
        text=data['instruction'].partition('\nCurrent instruction:')[2].strip() or data['instruction']
        raw=data.get('requested_policy_guidance')
        g=normalize_guidance(raw,shape) if raw else guidance([],shape)
        output.append(dict(frame_index=i,instruction=text,semantic_phase='recorded_policy_command',
                           coordinate_source='as issued by online agent',guidance=g))
    for j,r in enumerate(teacher):
        i=len(prefix)+j;m=motions[j];points=[]
        expiry=max([int(k) for k in opening if k<j],default=-1)
        next_grip=next((k for k in grips if j<=k and not closed[j]),None)
        if next_grip is not None:
            uv=project_path(np.asarray([grips[next_grip]]),m['intrinsic'],m['extrinsic'],shape,keep_outside=True)[0]
            if uv is not None:points.append(dict(arm=arm,kind='source',uv=uv,coordinate_source='near-object executed grasp',event_frame=len(prefix)+next_grip))
        target=task_target(task,seed,arm,j,motions,entry,shape)
        if target and (expiry==-1 or next_grip is not None or closed[j] or task in ('click_alarmclock','click_bell','turn_switch','open_laptop')):
            points.append(target)
        name=stage_names.get(i)
        instruction=r['instruction'].partition('\nCurrent instruction:')[2].strip() or r['instruction']
        if name and name not in ('unnamed','move','completed'):
            instruction=instruction.rstrip()+' Current recorded step: '+name.replace('_',' ')+'.'
        g=guidance(points,shape)
        hint=guidance_language_hint(g)
        output.append(dict(frame_index=i,instruction=' '.join(filter(None,(instruction,hint))),semantic_phase=name or 'recorded_corrective_instruction',
                           coordinate_source='recorded recovery and grounded receiver',guidance=g))
    return [shape[1],shape[0]],output,None


def add_stage_index(record,run):
    frames=record['frames']
    if all(r.get('original_instruction') for r in frames):
        goal=frames[0]['original_instruction']
    else:
        native=phase_rows(run,'teacher')
        goal=next(r['original_instruction'] for r in native if r.get('original_instruction'))
    stages=[]
    previous=None
    for i,row in enumerate(frames):
        if not row.get('original_instruction'):row['original_instruction']=goal
        if row.get('semantic_phase')=='unnamed':
            row['semantic_phase']='recorded_corrective_instruction'
        key=(i>=record['prefix_frames'],row.get('subtask_id'),row.get('semantic_phase'),row['instruction'])
        if key!=previous:
            stage_id=row.get('subtask_id') or f'step_{len(stages)}'
            stages.append(dict(start_frame=i,end_frame=i,subtask_id=stage_id,
                               semantic_phase=row.get('semantic_phase'),instruction=row['instruction']))
        else:stages[-1]['end_frame']=i
        row.setdefault('subtask_id',stages[-1]['subtask_id'])
        previous=key
    record['segments']=stages
    record['schema']='robotwin-recovery-frames-v1'


def write_labels(path,record):
    payload=json.dumps(record,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
    if any(bad in payload for bad in (b'/home/',b'/data2/',b'/data/chenyiteng/',b'Bearer ')):
        raise ValueError((record['task'],record['seed'],'local metadata'))
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as raw, gzip.GzipFile(filename='',mode='wb',fileobj=raw,compresslevel=3,mtime=0) as out:
        out.write(payload)
    tmp.replace(path)


def export(item):
    task,seed,run=item['task'],item['seed'],Path(item['run'])
    root=DATA/'collected-random-review-1206'/f'recovered-{task}-{seed}'
    review_file=root/'finished.json'
    rel=f'labels/{task}/seed-{seed}.json.gz';file=STAGE/rel
    if file.is_file():
        saved=json.loads(gzip.decompress(file.read_bytes()))
        if ((review_file.is_file() and saved['annotation_source']=='expert_pipeline_reviewed') or
            (not review_file.is_file() and saved.get('export_version')=='native-stage-spans-v2')):
            if 'schema' not in saved:
                add_stage_index(saved,run)
                write_labels(file,saved)
            seen=sum(bool((r.get('guidance') or {}).get('event_points')) for r in saved['frames'])
            n=len(saved['frames'])
            return dict(task=task,seed=seed,source=saved['annotation_source'],frames=n,frames_with_point=seen,
                        frames_without_point=n-seen,path=rel,bytes=file.stat().st_size)
    prefix=phase_rows(run,'prefix_replay');teacher=phase_rows(run,'teacher')
    if review_file.is_file():
        selection=read(root/'selected.json')['episodes'][0]
        if Path(selection['recovery_run'])!=run:raise ValueError((task,seed,'wrong reviewed run'))
        shape,rows,detail=reviewed(root,task,seed,read(review_file),len(prefix)+len(teacher))
        origin='expert_pipeline_reviewed'
    else:
        shape,rows,detail=derived(item,run,prefix,teacher)
        origin='execution_derived'
    file.parent.mkdir(exist_ok=True,parents=True)
    points=sum(bool((r.get('guidance') or {}).get('event_points')) for r in rows); empty=len(rows)-points
    record=dict(task=task,seed=seed,annotation_source=origin,export_version='native-stage-spans-v2',coordinate_image_wh=shape,reviewed_annotation=detail,
                frames=rows,prefix_frames=len(prefix),repair_frames=len(teacher))
    add_stage_index(record,run)
    write_labels(file,record)
    return dict(task=task,seed=seed,source=origin,frames=len(rows),frames_with_point=points,frames_without_point=empty,
                path=rel,bytes=file.stat().st_size)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=5);a=p.parse_args()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:rows=list(pool.map(export,freeze(),chunksize=1))
    dump(STAGE/'annotations.json',dict(episodes=rows,by_source=dict(Counter(r['source'] for r in rows))))
    print(json.dumps({'episodes':len(rows),'frames':sum(r['frames'] for r in rows),'sources':dict(Counter(r['source'] for r in rows))}))
