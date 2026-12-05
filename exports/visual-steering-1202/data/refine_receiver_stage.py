"""Split a mixed pan-position/bread-place stage from the pinned expert's serial commands.

Only for archived place_bread_skillet expert episodes. The caller supplies the
archived scene_info, canonical action rows and their native indices. This does
not infer contact, invent target coordinates, or apply to agent recovery runs.
"""
from copy import deepcopy

import numpy as np


def refine_handover_stage(labels, action, native_indices, *, joint_epsilon=1e-6):
    """Separate donor-only presentation from receiver approach in serial experts.

    The archived handover experts move the donor, then grasp with the receiver.
    Split only when actual QPOS commands prove that order, not from phase names.
    This helper creates no coordinates and never changes recorded state/actions.
    """
    result=deepcopy(labels);report=[]
    if labels.get('task') not in ('handover_mic','handover_block','put_bottles_dustbin'):
        return result,dict(status='not_applicable',splits=[])
    commands=np.asarray(action);indices=np.asarray(native_indices)
    if commands.shape!=(len(indices),14):raise ValueError('Aligned QPOS14 required')
    moves={a:np.r_[0,np.max(np.abs(np.diff(commands[:,o:o+6],axis=0)),axis=1)]
           for a,o in [('left',0),('right',7)]}
    events=sorted({(int(e['native_frame']),e['arm'],e['kind']) for s in labels['segments'] for e in s.get('verified_events',[])})
    updated=[]
    for s in result['segments']:
        lo,hi=s['start_frame'],s['end_frame']
        pending=[e for e in events if e[2]=='grasp' and indices[lo]<=e[0]<=indices[hi]]
        if len(pending)!=1 or len(s['arms'])!=2:updated.append(s);continue
        at,receiver,_=pending[0];donor='right' if receiver=='left' else 'left'
        history=[kind for t,a,kind in events if a==donor and t<indices[lo]]
        if not history or history[-1]!='grasp':updated.append(s);continue
        grasp=int(np.searchsorted(indices,at,side='left'))
        moving=np.flatnonzero(moves[receiver][lo:grasp+1]>joint_epsilon)+lo
        if not len(moving):updated.append(s);continue
        boundary=int(moving[0])
        if boundary<=lo+1 or not np.any(moves[donor][lo:boundary]>joint_epsilon) or np.any(moves[donor][boundary:grasp+1]>joint_epsilon):
            updated.append(s);continue
        present=deepcopy(s);receive=deepcopy(s)
        present.update(end_frame=boundary-1,subtask_id=s['subtask_id']+'_present',arms=[donor],
            semantic_phase='present_for_handover',instruction=f'Use the {donor} arm to present the held object at the aerial handover position before the {receiver} arm approaches.')
        receive.update(start_frame=boundary,subtask_id=s['subtask_id']+'_receive',
            semantic_phase='receive_at_handover',instruction=f'Hold the presented object steady with the {donor} arm while the {receiver} arm approaches and grasps its exposed receiving part.')
        for part in (present,receive):
            part['operation_points']=[];part['spatial_targets']=[]
            part['point_visibility']={a:dict(source=False,target=False) for a in part['arms']}
            part['verified_events']=[deepcopy(e) for e in s.get('verified_events',[]) if int(e['native_frame'])<=int(indices[part['end_frame']])]
        report.append(dict(original=[lo,hi],split=boundary,receiver=receiver,donor=donor,
            receiver_grasp_native=at,first_receiver_joint_step=float(moves[receiver][boundary]),
            donor_max_step_while_receiving=float(moves[donor][boundary:grasp+1].max())))
        updated.extend([present,receive])
    result['segments']=updated
    if report:result.pop('visual_review_version',None);result['target_review_pending']=True
    evidence=dict(status='split' if report else 'already_separated_or_no_serial_overlap',splits=report,
        basis='Pinned serial expert donor placement then receiver grasp; actual QPOS14 changes, excluding gripper.',joint_epsilon=joint_epsilon)
    if report:result['handover_stage_refinement']=evidence
    return result,evidence


def refine_skillet_receiver_stage(labels, action, native_indices, scene_info, *, joint_epsilon=1e-6):
    """Return copied labels and motion evidence; leave already-separated stages intact.

    The expert performs joint lifting, moves only the pan arm, then places the
    bread using only the opposite arm. An action row is paired with the
    observation BEFORE that action, so the first bread command is the split.
    1e-6 is a numeric tolerance on six joint commands, excluding the gripper;
    inspected stationary command rows are exactly equal, not TCP-stability guesses.
    """
    updated=deepcopy(labels)
    if labels.get('task')!='place_bread_skillet':
        return updated,dict(status='not_applicable')

    def unresolved(reason):
        return updated,dict(status='needs_review',reason=reason)

    receiver=(scene_info or {}).get('info',scene_info or {}).get('{a}')
    if receiver not in ('left','right'):
        return unresolved('Archived scene_info must identify the skillet arm in {a}.')
    bread='right' if receiver=='left' else 'left'
    commands=np.asarray(action);indices=np.asarray(native_indices)
    if commands.ndim!=2 or commands.shape[1]!=14 or len(commands)!=len(indices) or not np.isfinite(commands).all():
        return unresolved('Expected aligned finite canonical absolute QPOS14 action rows.')
    if len(indices)<2 or not np.all(np.diff(indices)>0):
        return unresolved('Native indices must increase strictly.')
    events={(e['arm'],e['kind'],int(e['native_frame']))
            for s in labels['segments'] for e in s.get('verified_events',[])}
    releases=sorted(at for arm,kind,at in events if arm==bread and kind=='release')
    if not releases:
        return unresolved('No verified bread release bounds the placement operation.')
    release=releases[0]
    grasps={arm:[at for a,kind,at in events if a==arm and kind=='grasp' and at<release]
            for arm in (receiver,bread)}
    if not all(grasps.values()):
        return unresolved('Both verified acquisitions are required before receiver positioning.')
    lo=int(np.searchsorted(indices,max(max(v) for v in grasps.values()),side='right'))
    hi=int(np.searchsorted(indices,release,side='right'))-1
    if not 0<=lo<hi<len(commands):
        return unresolved('The acquisition-to-release interval is not inside the recorded commands.')
    movement={}
    for arm,offset in [('left',0),('right',7)]:
        movement[arm]=np.r_[0,np.max(np.abs(np.diff(commands[:,offset:offset+6],axis=0)),axis=1)]
    receiver_moves=np.flatnonzero(movement[receiver][lo:hi+1]>joint_epsilon)+lo
    if not len(receiver_moves):
        return unresolved('No recorded receiver-positioning motion after acquisition.')
    last_receiver=int(receiver_moves[-1])
    if movement[bread][last_receiver]>joint_epsilon:
        return unresolved('The receiver does not finish in an independent positioning phase.')
    bread_moves=np.flatnonzero(movement[bread][last_receiver+1:hi+1]>joint_epsilon)+last_receiver+1
    if not len(bread_moves):
        return unresolved('No independent bread placement follows receiver positioning.')
    boundary=int(bread_moves[0])
    evidence=dict(status='already_separated',receiver_arm=receiver,bread_arm=bread,
        receiver_last_command_frame=last_receiver,placement_start_frame=boundary,
        placement_start_native_frame=int(indices[boundary]),release_native_frame=release,
        joint_epsilon=joint_epsilon,first_bread_joint_step=float(movement[bread][boundary]),
        receiver_max_step_during_place=float(movement[receiver][boundary:hi+1].max()),
        basis='Pinned expert: both lift, receiver-only move_to_pose, bread-only place_actor.',
        expert_source_sha256=labels.get('provenance',{}).get('source_sha256'))
    mixed=next((i for i,s in enumerate(labels['segments'])
                if s['start_frame']<=last_receiver<boundary<=hi<=s['end_frame']),None)
    if mixed is None:
        return updated,evidence
    old=labels['segments'][mixed]
    positioning=deepcopy(old);placement=deepcopy(old)
    positioning.update(end_frame=boundary-1,subtask_id=old['subtask_id']+'_receiver_position',
        semantic_phase='position_receiver',
        instruction=f'Lift both held objects. Use the {receiver} arm to move the skillet inward and orient its opening upward. Keep the bread held steady with the {bread} arm while positioning the skillet.')
    placement.update(start_frame=boundary,subtask_id=old['subtask_id']+'_place_bread',
        semantic_phase='place_into_positioned_receiver',
        instruction=f'Hold the positioned skillet steady with the {receiver} arm. Use the {bread} arm to carry the bread over the skillet interior, lower it, and release it into the skillet.')
    for part in (positioning,placement):
        part['operation_points']=[];part['spatial_targets']=[]
        part['point_visibility']={arm:dict(source=False,target=False) for arm in part['arms']}
        part['verified_events']=[deepcopy(e) for e in old.get('verified_events',[])
                                 if int(e['native_frame'])<=int(indices[part['end_frame']])]
    updated['segments'][mixed:mixed+1]=[positioning,placement]
    updated.pop('visual_review_version',None)
    updated['target_review_pending']=True
    evidence.update(status='split',source_segment=mixed,
                    original_interval=[old['start_frame'],old['end_frame']],
                    new_intervals=[[positioning['start_frame'],positioning['end_frame']],
                                   [placement['start_frame'],placement['end_frame']]])
    updated['receiver_stage_refinement']=evidence
    return updated,evidence
