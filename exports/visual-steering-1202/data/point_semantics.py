"""User-approved two-shape semantics, shared by expert and collected labels.

This mapping changes visual roles only; physical grasp/release events retain
their original evidence. Operation points already identify the actual object.
"""
TARGET_OPERATIONS={'beat_block_hammer','stamp_seal','click_bell','click_alarmclock',
                   'press_stapler','turn_switch'}
HOLD_GOALS={'adjust_bottle','pick_diverse_bottles','pick_dual_bottles','lift_pot','grab_roller'}
SOURCE_OPERATIONS={'open_laptop','open_microwave','put_object_cabinet','lift_pot',
    'adjust_bottle','rotate_qrcode','shake_bottle','shake_bottle_horizontally','dump_bin_bigbin','hanging_mug'}

def apply_semantics(label,indices,expert_demo=True):
    if label.get('visual_review_version') in ('stage_source_target_v3','task_goal_v4'):
        return label
    task=label['task'];segments=label['segments']
    for s in segments:
        for p in s.get('operation_points',[]):
            if p.get('coordinate_source')=='reviewed_destination_surface':
                p['semantic_role']='target'
                continue
            if p.get('semantic_role') in ('source','target'):
                continue
            role='target' if task in TARGET_OPERATIONS else 'source'
            if task=='scan_object':
                # Box presentation is source; a scanner's reading target is destination.
                desc=p['description'].lower()
                role='target' if any(x in desc for x in ('target','scanner','scanning','scan-facing','alignment')) else 'source'
            elif task=='hanging_mug':
                desc=p['description'].lower()
                role='target' if desc.startswith(('free tip','exposed tip','tip of','the peg','the rack','rack','metal rack')) else 'source'
            elif task not in TARGET_OPERATIONS|SOURCE_OPERATIONS:
                raise ValueError(f'Operation-point task needs an explicit mapping: {task}')
            p['semantic_role']=role
        # Tool-target steps keep the actual held tool's last verified source.
        if any(p.get('semantic_role')=='target' for p in s.get('operation_points',[])):
            for arm in s['arms']:
                history=sorted({(int(e['native_frame']),e['kind']) for prev in segments
                    for e in prev.get('verified_events',[]) if e['arm']==arm and
                    int(e['native_frame'])<=int(indices[s['start_frame']])})
                if history and history[-1][1]=='grasp':
                    event=dict(arm=arm,kind='grasp',native_frame=history[-1][0])
                    if event not in s['verified_events']:s['verified_events'].append(event)
        if task in HOLD_GOALS:
            # These expert tasks finish holding at a goal, without an open event.
            # Use the actual final active frame, not a fabricated release timestamp.
            goals=[]
            for arm in s['arms']:
                end=max(x['end_frame'] for x in segments if arm in x['arms'])
                goals.append(dict(arm=arm,native_frame=int(indices[end]),
                    description='Desired held-object TCP position; keep the grasp/contact closed.'))
                if task=='adjust_bottle' and expert_demo:
                    # Pinned expert places bottle functional point 0 at this pose,
                    # without opening. The object destination is clearer than a
                    # wrist/TCP offset, which can project outside the head image.
                    goals[-1].update(world_xyz=[-.25 if arm=='left' else .25,-.12,.95],
                        coordinate_source='expert_object_functional_goal',
                        description='Desired bottle functional point 0 position from the expert target pose; keep holding.')
            s['spatial_targets']=goals
        if task in ('handover_block','handover_mic'):
            grasps=sorted({(int(e['native_frame']),e['arm']) for step in segments for e in step.get('verified_events',[]) if e['kind']=='grasp'})
            if len(grasps)==2 and grasps[0][1]!=grasps[1][1]:
                (_,giver),(receive_frame,receiver)=grasps
                giver_release=next((int(e['native_frame']) for step in segments for e in step.get('verified_events',[])
                    if e['kind']=='release' and e['arm']==giver and int(e['native_frame'])>=receive_frame),None)
                goals=[]
                if giver in s['arms'] and int(indices[s['start_frame']])<=receive_frame:
                    goals.append(dict(arm=giver,native_frame=receive_frame,coordinate_source='demonstrated_handover_tcp_goal',
                        description='Present and keep holding at this aerial handover location until the receiving grasp is secure.'))
                if task=='handover_mic' and receiver in s['arms'] and giver_release is not None and int(indices[s['start_frame']])>=giver_release:
                    end=max(x['end_frame'] for x in segments if receiver in x['arms'])
                    goals.append(dict(arm=receiver,native_frame=int(indices[end]),coordinate_source='demonstrated_final_hold_tcp_goal',
                        description='Final microphone holding location after the transfer; keep the receiving gripper closed.'))
                if goals:s['spatial_targets']=goals
        if task=='dump_bin_bigbin' and 'left' in s['arms'] and any(x in s.get('semantic_phase','') for x in ('pour','tilt','shake')):
            s['spatial_targets']=[dict(arm='left',native_frame=int(indices[s['end_frame']]),
                coordinate_source='demonstrated_pouring_tcp_goal',description='Demonstrated held-bin pouring pose above the receiving bin; keep holding and tilt the opening as instructed.')]
        for goal in s.get('spatial_targets',[]):
            arm=goal['arm']
            history=sorted({(int(e['native_frame']),e['kind']) for step in segments for e in step.get('verified_events',[])
                if e['arm']==arm and int(e['native_frame'])<=int(indices[s['start_frame']])})
            if history and history[-1][1]=='grasp':
                event=dict(arm=arm,kind='grasp',native_frame=history[-1][0])
                if event not in s['verified_events']:s['verified_events'].append(event)
    label['point_semantics']='source-disc_target-cross-v2'
    return label
