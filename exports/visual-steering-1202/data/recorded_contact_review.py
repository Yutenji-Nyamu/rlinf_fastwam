"""Ground offline labels in the actual collected policy/recovery trajectory."""
from __future__ import annotations
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from build_visual_pair import calibration_at
from robotwin50_native import project_path
from review_versions import CONTACT_TASKS, REPLANNED_SCAN_VERSION
from visual_guidance import _marker_dimensions

ARMS = ('left', 'right')


def _observation_uv(native, frame, point, shape):
    idx = int(native['indices'][frame])
    return project_path(np.asarray([point]), calibration_at(native['intrinsic'], idx, (3, 3)),
                        calibration_at(native['extrinsic'], idx, (3, 4)), shape, keep_outside=True)[0]


def _interval(segment, start, end):
    part = deepcopy(segment)
    part.update(start_frame=start, end_frame=end)
    part['verified_events'] = [e for e in part.get('verified_events', []) if start <= e['native_frame'] <= end]
    return part


def _clear(phase):
    phase['operation_points'] = []
    phase['spatial_targets'] = []
    phase['point_visibility'] = {arm: {'source': False, 'target': False} for arm in phase['arms']}


def scanned_policy_chunk_starts(run, count):
    boundaries = {0}
    for f in Path(run).glob('chunk-*-after.json'):
        state = json.loads(f.read_bytes()).get('episode_status',{})
        end = state.get('policy_actions')
        if isinstance(end,int) and 0 < end < count:
            boundaries.add(end)
    return sorted(boundaries)


def _replanned_scan(commands, xyz, uv, scanner, grasped, scanner_arm, tolerance, chunk_starts):
    # Replan time comes from the live agent. A visible scan aim is pinned to one
    # actual box-face pose only after the receiving surface is sufficiently steady.
    replans = [c for c in commands if c['start_frame'] >= grasped]
    if not replans or replans[-1]['end_frame'] != len(xyz)-1:
        return None
    if any(a['end_frame']+1 != b['start_frame'] for a,b in zip(replans,replans[1:])):
        return None
    if not all(any(p.get('kind')=='target' and p.get('arm')==scanner_arm
                   for p in (c.get('requested_guidance') or {}).get('event_points',[])) for c in replans):
        return None
    distance = np.linalg.norm(scanner-xyz,axis=1)
    if distance[grasped]-distance[-1] <= .025:
        return None
    phases = []
    def add(kind, start, end, anchor, command, **metrics):
        if start<=end:
            phases.append(dict(kind=kind,start=start,end=end,anchor=anchor,anchor_xyz=xyz[anchor].tolist(),
                               command_start=command,**metrics))
    def stable_suffix(lo,hi):
        pixels=np.linalg.norm(uv[lo:hi+1,None]-uv[None,lo:hi+1],axis=-1)
        metres=np.max(np.abs(xyz[lo:hi+1,None]-xyz[None,lo:hi+1]),axis=-1)
        for offset in range(hi-lo+1):
            # Pick an observed point that covers the whole scan interval. The
            # camera footprint and 2.5 cm native task tolerance both apply.
            pd=pixels[offset:,offset:].max(axis=1)
            md=metres[offset:,offset:].max(axis=1)
            cover=np.maximum(pd/tolerance,md/.025)
            nearest=int(cover.argmin())
            if cover[nearest] <= 1:
                start=lo+offset
                return start,start+nearest,float(pd[nearest]),float(md[nearest])
    for command in replans:
        lo,hi=command['start_frame'],command['end_frame']
        whole=stable_suffix(lo,hi)
        cuts=[lo,hi+1]
        if phases and whole[0]>lo:
            # A new action chunk presents a fresh observation even when the
            # high-level command continues. Split only when one cross cannot
            # represent the physical box face throughout that command.
            cuts[1:1]=[f for f in chunk_starts if lo<f<=hi]
        for begin,stop in zip(cuts,cuts[1:]):
            end=stop-1
            start,anchor,pixel_error,metric_error=whole if (begin,end)==(lo,hi) else stable_suffix(begin,end)
            if start==end and begin!=end:
                return None
            if not phases:
                initial_command=next((c['start_frame'] for c in commands if c['start_frame']<=grasped<=c['end_frame']),0)
                add('present',grasped,lo-1,anchor,initial_command)
            if start>begin and phases and phases[-1]['kind']=='scan':
                # The first pre-action image of a new chunk may still show
                # the previous pose. Keep its true scan goal while it fits.
                previous=phases[-1];prior=previous['anchor']
                pd=np.linalg.norm(uv[begin:start]-uv[prior],axis=1)
                md=np.max(np.abs(xyz[begin:start]-xyz[prior]),axis=1)
                too_far=np.flatnonzero((pd>tolerance)|(md>.025))
                held=int(too_far[0]) if len(too_far) else len(pd)
                if held:
                    if previous['command_start']==lo:
                        previous['end']+=held
                        previous['face_max_error_px']=max(previous['face_max_error_px'],float(pd[:held].max()))
                        previous['face_max_axis_metres']=max(previous['face_max_axis_metres'],float(md[:held].max()))
                    else:
                        add('scan',begin,begin+held-1,prior,lo,
                            face_max_error_px=float(pd[:held].max()),face_max_axis_metres=float(md[:held].max()))
                    begin+=held
            add('present',begin,start-1,anchor,lo)
            add('scan',start,end,anchor,lo,face_max_error_px=pixel_error,face_max_axis_metres=metric_error)
    return phases


def measure_scan(native, shape, commands=(), chunk_starts=()):
    # Native play_once directs the scanner's functional:0 at the box's functional:1.
    scenes = native.get('scene_points', [])
    if not scenes or not all('functional:1' in s.get('object', {}).get('points', {}) and 'scanner' in s for s in scenes):
        return {'status': 'visual_review', 'reason': 'box functional point absent from recorded scene'}
    events = native['events']
    closes = {arm: [e['native_frame'] for e in events if e['arm'] == arm and e['kind'] == 'close'] for arm in ARMS}
    if not all(len(v) == 1 for v in closes.values()) or any(e['kind'] == 'open' for e in events):
        return {'status': 'visual_review', 'reason': 'requires separate acquisition or release intervals'}
    at = {arm: closes[arm][0] for arm in ARMS}
    grasped = max(at.values()) + 1
    if grasped >= len(scenes):
        return {'status': 'visual_review', 'reason': 'acquisition reaches the terminal action'}
    # Compare both possible assignments at actual closure, then check the two
    # hands individually prefer the assigned object, to avoid guessing arm identity.
    assignment = {}
    for arm, f in at.items():
        tcp = native['arms'][arm]['tcp'][f, :3]
        dist = {a: np.linalg.norm(tcp-scenes[f][a]['pose_wxyz'][:3]) for a in ('object','scanner')}
        assignment[arm] = min(dist, key=dist.get)
    if len(set(assignment.values())) != 2:
        return {'status': 'visual_review', 'reason': 'ambiguous object/hand assignment at closure'}
    box_arm = next(a for a in ARMS if assignment[a] == 'object')
    scanner_arm = next(a for a in ARMS if a != box_arm)
    xyz = np.asarray([s['object']['points']['functional:1'] for s in scenes])
    body = np.asarray([s['object']['pose_wxyz'][:3] for s in scenes])
    if body[-1,2]-body[grasped-1,2] <= .025:
        return {'status':'visual_review','reason':'native success without a resolved box lift'}
    projected = [_observation_uv(native, i, pos, shape) for i, pos in enumerate(xyz)]
    if any(v is None for v in projected):
        return {'status': 'visual_review', 'reason': 'scan face passes behind camera'}
    uv = np.asarray(projected)
    tolerance = _marker_dimensions(shape)['cross_half_length_px']
    # Keep one instruction/marker over the final scan. The box has to stay
    # within the native task's 2.5 cm tolerance and one drawn cross half-length.
    def still_present(f):
        return (np.max(np.abs(xyz[f:] - xyz[f])) <= .025
                and np.linalg.norm(uv[f:] - uv[f], axis=1).max() <= tolerance)
    ready = next(f for f in range(grasped, len(uv)) if still_present(f))
    tip = [s['scanner'].get('points',{}).get('functional:0') for s in scenes]
    if any(p is None for p in tip):
        return {'status':'visual_review','reason':'recorded optical point missing on the scanner'}
    tip=np.asarray(tip)
    if ready>=len(uv)-1 or np.linalg.norm(tip[ready]-xyz[ready])-np.linalg.norm(tip[-1]-xyz[-1]) <= .025:
        phases=_replanned_scan(commands,xyz,uv,tip,grasped,scanner_arm,tolerance,chunk_starts)
        if not phases:
            return {'status':'visual_review','reason':'separate scan attempts could not be grounded in recorded commands and receiving-face geometry'}
        scans=[p for p in phases if p['kind']=='scan']
        return dict(status='measured',mode='recorded_replans',scan_plan_version=REPLANNED_SCAN_VERSION,box_arm=box_arm,scanner_arm=scanner_arm,grasp_frames=at,
                    present_start=grasped,scan_start=scans[0]['start'],phases=phases,
                    command_frames=[c['start_frame'] for c in commands],policy_chunk_starts=list(chunk_starts),
                    scan_anchor_max_error_px=max(p['face_max_error_px'] for p in scans),cross_half_length_px=tolerance)
    return dict(status='measured', box_arm=box_arm, scanner_arm=scanner_arm, grasp_frames=at,
                present_start=grasped, scan_start=ready, anchor_xyz=xyz[ready].tolist(),
                scan_anchor_uv=uv[ready].tolist(), final_scan_face_uv=uv[-1].tolist(),
                scan_anchor_max_error_px=float(np.linalg.norm(uv[ready:]-uv[ready],axis=1).max()),
                cross_half_length_px=tolerance)


def _scan(label, native, shape, context):
    commands=context.get('recorded_policy_commands')
    if commands is None:
        from recovery_execution import recorded_execution_evidence, terminal_attempt
        run=Path(context['source_run'])
        records=run/'native_steps/policy/steps.jsonl'
        commands=[]
        if records.is_file():
            logs,_=terminal_attempt([json.loads(l) for l in records.read_text().splitlines()])
            if len(logs)==len(native['indices']):
                commands=recorded_execution_evidence(run,logs).get('recorded_policy_commands',[])
    plan=measure_scan(native,shape,commands,scanned_policy_chunk_starts(context['source_run'],len(native['indices'])))
    if plan['status']!='measured': return plan
    grasped,ready=plan['present_start'],plan['scan_start']
    at,box_arm,scanner_arm=plan['grasp_frames'],plan['box_arm'],plan['scanner_arm']
    rows = []
    for s in label['segments']:
        if s['start_frame'] >= grasped:
            break
        part = _interval(s, s['start_frame'], min(grasped-1, s['end_frame']))
        part['operation_points'] = [q for q in part.get('operation_points', []) if q.get('semantic_role','source') == 'source']
        part['spatial_targets'] = []
        for a in part.get('point_visibility', {}).values():
            a['target'] = False
        if s['end_frame'] >= grasped:
            pending = [a for a in ARMS if at[a] >= part['start_frame']]
            part['instruction'] = ' '.join(f'Grasp the {"tea box" if a==box_arm else "scanner handle"} with the {a} hand.' for a in pending)
        rows.append(part)
    stages=plan.get('phases') or [dict(kind='present',start=grasped,end=ready-1,anchor=ready,anchor_xyz=plan['anchor_xyz']),
                                dict(kind='scan',start=ready,end=len(native['indices'])-1,anchor=ready,anchor_xyz=plan['anchor_xyz'])]
    command_text={c['start_frame']:c['instruction'] for c in commands}
    for stage in stages:
        start,end,f=stage['start'],stage['end'],stage['anchor']
        if start > end:
            continue
        if stage['kind']=='present':
            phase,arm='present_tea_box',box_arm
            desc='Airborne presentation goal for the held tea box.'
            instruction=f'Bring the tea box with the {box_arm} hand to the indicated presentation position. Keep the scanner held in the {scanner_arm} hand.'
        else:
            phase,arm='align_scanner_to_presented_face',scanner_arm
            desc='Receiving face of the box in its presented pose.'
            instruction=command_text.get(stage.get('command_start'),
                       f'Keep the tea box presented with the {box_arm} hand. Aim the {scanner_arm}-hand scanner at the indicated face and adjust its alignment to scan the box.')
        if 'phases' not in plan:
            instruction=(f'Lift and present the tea box with the {box_arm} hand at the indicated position. Keep the scanner held in the {scanner_arm} hand.'
                         if stage['kind']=='present' else
                         f'Hold the presented tea box steady with the {box_arm} hand and aim the {scanner_arm}-hand scanner at its indicated face to scan it.')
        part = _interval(label['segments'][-1], start, end)
        part.update(arms=list(ARMS), subtask_id=phase, semantic_phase=phase, instruction=instruction)
        _clear(part)
        part['point_visibility'][arm]['target'] = True
        part['spatial_targets'] = [dict(arm=arm, native_frame=f, world_xyz=stage['anchor_xyz'], point_id='object/functional:1',
                coordinate_source='recorded_box_presentation' if arm==box_arm else 'recorded_presented_scan_face', description=desc)]
        rows.append(part)
    label['segments'] = rows
    return plan


def _press(label, native, shape, context):
    segments = label['segments']
    run = Path(context['source_run'])
    calibration = run.parent / 'static-contact-measurement.json'
    anchor = None
    if calibration.is_file():
        m = json.loads(calibration.read_bytes())
        if (m['confirmed'] and m['task']==label['task'] and m['seed']==int(run.parent.name.removeprefix('seed-'))):
            anchor = m
    # For newer captures the task contact comes from the actor directly.
    if anchor is None and label['task']=='click_alarmclock' and native.get('scene_points'):
        actor=native['scene_points'][0].get('alarm', {})
        if 'contact:0' in actor.get('points', {}):
            anchor=dict(world_xyz=actor['points']['contact:0'],point_id='alarm/contact:0',
                        arm='left' if actor['pose_wxyz'][0] < 0 else 'right')
    active = next((s for s in segments if len(s['arms'])==1 and
                   (s.get('spatial_targets') or any(p.get('semantic_role')=='target' for p in s.get('operation_points',[])))), None)
    if active is None and anchor is None:
        return {'status':'visual_review','reason':'no verified button or arm'}
    arm = anchor['arm'] if anchor else active['arms'][0]
    if anchor:
        anchor_uv = _observation_uv(native,0,anchor['world_xyz'],shape)
    else:
        p = next((p for p in active.get('operation_points',[]) if p.get('semantic_role')=='target'),None)
        anchor_uv = None if p is None else np.asarray(p['uv_normalized'])*[shape[1]-1,shape[0]-1]
    corrections = []
    for i, s in enumerate(segments):
        start, end = s['start_frame'], s['end_frame']
        if not s['arms'] and i+1 < len(segments) and arm in segments[i+1]['arms'] and anchor_uv is not None:
            tcp=native['arms'][arm]['tcp']
            uv0,uv1=(_observation_uv(native,t,tcp[t,:3],shape) for t in (start,end))
            if uv0 is None or uv1 is None: continue
            toward=np.linalg.norm(np.asarray(uv0)-anchor_uv) - np.linalg.norm(np.asarray(uv1)-anchor_uv)
            physical=float(np.linalg.norm(tcp[end,:3]-tcp[start,:3]))
            if physical>.03 and toward>_marker_dimensions(shape)['cross_half_length_px']:
                s.update(arms=[arm], semantic_phase='approach_button', subtask_id='approach_button_'+str(start),
                         instruction=f'Approach the top button with the {arm} fingertip and align for a downward press. Keep the device standing on the table.')
                _clear(s)
                if anchor is None:
                    s['operation_points']=[deepcopy(p) for p in active.get('operation_points',[]) if p.get('semantic_role')=='target']
                s['point_visibility'][arm]['target']=True
                corrections.append(dict(start=start,end=end,tcp_displacement_m=physical,progress_toward_button_px=float(toward)))
        if anchor and arm in s['arms'] and s.get('point_visibility',{}).get(arm,{}).get('target'):
            s['operation_points']=[p for p in s.get('operation_points',[]) if not(p['arm']==arm and p.get('semantic_role')=='target')]
            s['spatial_targets']=[p for p in s.get('spatial_targets',[]) if p['arm']!=arm]
            s['spatial_targets'].append(dict(arm=arm,native_frame=0,world_xyz=anchor['world_xyz'],point_id=anchor['point_id'],
                coordinate_source='static_alarm_button_contact',description='Native top-button contact on the static alarm.'))
    return dict(status='measured' if anchor or corrections else 'visual_review',approach_corrections=corrections,
                button_uv=list(anchor_uv) if anchor is not None and anchor_uv is not None else None)


def _regrasp(label, native, context):
    spans = context.get('executed_tool_spans', [])
    if not context.get('tool_counts_match_recorded_teacher') or len(spans)<2:
        return {'status':'reviewed_actions'}
    opening, align = spans[-2:]
    if not ('open' in opening['action'] and 'regrasp' in opening['action'] and
            'align' in align['action'] and 'grip' in align['action'] and align['stop_reason']=='native_success'):
        return {'status':'reviewed_actions'}
    arm=next((a for a in ARMS if a in opening['action']),None)
    rows=label['segments']
    if len(rows)<2 or opening['start_frame']<=rows[0]['start_frame']:
        return {'status':'visual_review','reason':'missing strike or grip interval before the terminal approach'}
    last=rows[-1]
    if (arm is None or last['end_frame']!=align['end_frame'] or not last.get('point_visibility',{}).get(arm,{}).get('source')
            or not any(e['arm']==arm and e['kind']=='open' and opening['start_frame']<=e['native_frame']<=opening['end_frame'] for e in native['events'])):
        return {'status':'visual_review','reason':'terminal regrasp needs contact confirmation'}
    prefix=[]
    for s in rows:
        if s['start_frame']>=opening['start_frame']:break
        prefix.append(_interval(s,s['start_frame'],min(s['end_frame'],opening['start_frame']-1)))
    if prefix[-1]['end_frame']<rows[-2]['end_frame'] and prefix[-1]['semantic_phase'].lower()=='strike':
        prefix[-1]['instruction']=f'Bring the held hammer down toward the red block with the {arm} hand.'
    release=_interval(rows[-2],opening['start_frame'],opening['end_frame'])
    release.update(arms=[arm],semantic_phase='open_for_regrasp',subtask_id='open_for_regrasp',
                   instruction=f'Open the {arm} gripper to free the hammer handle for a new approach.')
    _clear(release)
    align_part=_interval(last,align['start_frame'],align['end_frame'])
    align_part.update(semantic_phase='align_to_regrasp',subtask_id='align_to_regrasp',
                      instruction=f'With the {arm} gripper open, move toward the exposed hammer handle to align for another grasp.')
    label['segments']=prefix+[release,align_part]
    return dict(status='measured',open_frames=[opening['start_frame'],opening['end_frame']],
                align_frames=[align['start_frame'],align['end_frame']],terminal_result='success_during_alignment')


def apply_recorded_contact(config, label, native, shape, execution):
    if config.get('native_format')!='recorded_npz' or config['name'] not in CONTACT_TASKS:
        return None
    if not execution: raise ValueError('Recorded contact review requires actual execution context')
    if config['name']=='scan_object': return _scan(label,native,shape,execution)
    if config['name']=='beat_block_hammer': return _regrasp(label,native,execution)
    return _press(label,native,shape,execution)
