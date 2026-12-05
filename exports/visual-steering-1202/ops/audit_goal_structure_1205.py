"""Read all label JSONs without loading images, trajectories, models or simulator."""
import argparse
import collections
import json
import math
import time
from pathlib import Path


def valid_operation_uv(point):
    """Match robotwin50_language.validate_annotations, including projected offscreen points."""
    uv=point.get('uv_normalized',[])
    geometry_source=point.get('coordinate_source')=='recorded_sim_actor_functional_point'
    return isinstance(uv,(list,tuple)) and len(uv)==2 and all(
        isinstance(v,(int,float)) and math.isfinite(v) and (geometry_source or 0<=v<=1)
        for v in uv)


def audit(root, expected_per_task=50):
    root=Path(root)
    manifest=json.loads((root/'source_manifest.json').read_text())
    configs={c['name']:c for c in manifest['sources']}
    totals=collections.Counter();versions=collections.Counter();targets=collections.Counter()
    sources=collections.Counter();cases=[];tasks={}
    scopes={name:dict(counts=collections.Counter(),target_modes=collections.Counter(),
                     source_modes=collections.Counter())
            for name in ('v4_ready','v4_pending','historical')}
    for task,config in sorted(configs.items()):
        paths=sorted((root/'annotations'/task).glob('episode_*.json'))
        task_counts=collections.Counter(episodes=len(paths))
        expected=set(range(expected_per_task))
        seen=set()
        alignment=config.get('frame_alignment',{'start':0,'stride':1})
        if config.get('native_format')=='recorded_npz':alignment={'start':0,'stride':1}
        native=lambda frame:int(alignment.get('start',0))+int(frame)*int(alignment.get('stride',1))
        for path in paths:
            try:a=json.loads(path.read_text(encoding='utf-8'))
            except (ValueError,OSError) as error:
                totals['unreadable_label']+=1;task_counts['unreadable_label']+=1
                cases.append(dict(task=task,file=path.name,issues=['unreadable_label'],error=str(error)))
                continue
            episode=a['episode_index'];segments=a['segments']
            pending=bool(a.get('target_review_pending') or a.get('visual_semantics_pending'))
            is_v4=a.get('visual_review_version')=='task_goal_v4'
            reviewed=is_v4 and not pending
            scope='v4_ready' if reviewed else 'v4_pending' if is_v4 else 'historical'
            scoped=scopes[scope];scoped['counts']['episodes']+=1
            if episode in seen:
                totals['duplicate_episode']+=1;task_counts['duplicate_episode']+=1
                scoped['counts']['duplicate_episode']+=1
                cases.append(dict(task=task,episode=episode,file=path.name,scope=scope,issues=['duplicate_episode']))
            seen.add(episode)
            totals['episodes']+=1;versions[a.get('visual_review_version','unreviewed')]+=1
            totals['pending']+=pending;task_counts['pending']+=pending
            totals['task_goal_v4_ready']+=reviewed;task_counts['task_goal_v4_ready']+=reviewed
            next_start=0
            for i,s in enumerate(segments):
                totals['segments']+=1;scoped['counts']['segments']+=1
                issues=[];start=s['start_frame'];end=s['end_frame']
                if start!=next_start or end<start:issues.append('noncontiguous_stage_interval')
                next_start=end+1
                lo,hi=native(start),native(end);arms=set(s['arms']);events=s.get('verified_events',[])
                active_grasps={arm:sorted(int(e['native_frame']) for e in events
                    if e['arm']==arm and e['kind']=='grasp' and lo<=int(e['native_frame'])<=hi) for arm in arms}
                for e in events:
                    if e['kind']=='grasp' and int(e['native_frame'])<lo:
                        totals['historical_grasp_evidence_retained']+=1
                        scoped['counts']['historical_grasp_evidence_retained']+=1
                    if int(e['native_frame'])>hi:
                        totals['event_outside_current_stage']+=1
                        scoped['counts']['event_outside_current_stage']+=1
                operations=s.get('operation_points',[]);spatial=s.get('spatial_targets',[])
                visibility=s.get('point_visibility',{})
                for p in operations:
                    role=p.get('semantic_role','source');arm=p['arm'];reference=p.get('reference_frame')
                    if arm not in arms:issues.append('explicit_point_for_inactive_arm')
                    if not valid_operation_uv(p):issues.append('invalid_image_uv')
                    if role=='source':
                        mode=p.get('source_lifetime',p.get('lifetime',p.get('coordinate_source','image_unspecified')))
                        sources[mode]+=1;scoped['source_modes'][mode]+=1
                        if active_grasps.get(arm):
                            totals['explicit_source_consumed_inside_stage']+=1
                            scoped['counts']['explicit_source_consumed_inside_stage']+=1
                        old_grasp=any(e['arm']==arm and e['kind']=='grasp' and int(e['native_frame'])<lo for e in events)
                        if old_grasp and not active_grasps.get(arm) and visibility.get(arm,{}).get('source',True):
                            issues.append('explicit_held_source_candidate')
                        if reference is not None and reference<start and not active_grasps.get(arm):
                            totals['source_reference_precedes_stage_without_new_grasp']+=1
                            scoped['counts']['source_reference_precedes_stage_without_new_grasp']+=1
                    else:
                        mode='image:'+p.get('coordinate_source','unspecified')
                        targets[mode]+=1;scoped['target_modes'][mode]+=1
                for p in spatial:
                    mode='image' if 'uv_normalized' in p else 'world_xyz' if 'world_xyz' in p else 'tcp_endpoint'
                    mode=mode+':'+p.get('coordinate_source','unspecified')
                    targets[mode]+=1;scoped['target_modes'][mode]+=1
                    if p['arm'] not in arms:issues.append('explicit_target_for_inactive_arm')
                    if p.get('start_frame',start)<start or p.get('end_frame',end)>end:
                        issues.append('scheduled_goal_outside_stage')
                for arm in arms:
                    explicit_target=any(p['arm']==arm and p.get('semantic_role')=='target' for p in operations) or any(p['arm']==arm for p in spatial)
                    if visibility.get(arm,{}).get('target') and not explicit_target:
                        issues.append('target_visible_without_explicit_goal')
                    if visibility.get(arm,{}).get('source') and not active_grasps.get(arm) and not any(p['arm']==arm and p.get('semantic_role','source')=='source' for p in operations):
                        totals['source_flag_without_current_grasp_or_explicit_point']+=1
                        scoped['counts']['source_flag_without_current_grasp_or_explicit_point']+=1
                if not arms and (operations or spatial):issues.append('idle_stage_contains_explicit_points')
                if issues:
                    unique=sorted(set(issues));cases.append(dict(task=task,episode=episode,segment=i,
                        scope=scope,phase=s.get('semantic_phase'),frames=[start,end],issues=unique))
                    totals.update(unique);task_counts.update(unique)
                    scoped['counts'].update(unique);scoped['counts']['candidate_segments']+=1
        missing=sorted(expected-seen)
        totals['missing_labels']+=len(missing);task_counts['missing_labels']=len(missing)
        if missing:cases.append(dict(task=task,episodes=missing,issues=['missing_labels']))
        tasks[task]=dict(task_counts)
    return dict(time=time.time(),root=str(root),totals=dict(totals),versions=dict(versions),
        target_modes=dict(targets),source_modes=dict(sources),scopes=scopes,tasks=tasks,cases=cases,
        interpretation='Structural candidates, not visual ground truth. Historical physical events may remain as evidence while strict rendering suppresses them. Object correctness, projected offscreen position, target movement and stage semantics still require geometry/images.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50'))
    p.add_argument('--output',type=Path)
    p.add_argument('--expected-per-task',type=int,default=50)
    a=p.parse_args();result=audit(a.root,a.expected_per_task)
    output=a.output or a.root/'goal-structure-audit-1205.json'
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(dict(output=str(output),totals=result['totals'],versions=result['versions'],
        scopes=result['scopes'],target_modes=result['target_modes']),ensure_ascii=False))
