"""Resume RoboTwin stamp_seal.play_once from the observed grasp, using native task geometry."""
import json
from pathlib import Path

from expert_stages import STAMP_PLACEMENT_PRE_DIS


def recover(primitives):
    metadata=Path(__file__).with_suffix('.json')
    record=json.loads(metadata.read_bytes()) if metadata.is_file() else {}
    return run_from_state(primitives,before_grasp=bool(record.get('restart_official_grasp')),
                          pre_dis=record.get('placement_pre_dis_m',STAMP_PLACEMENT_PRE_DIS))


def run_from_state(primitives,*,before_grasp=False,pre_dis=STAMP_PLACEMENT_PRE_DIS):
    scene=primitives.expert_scene()
    contacts={}
    for arm in ('left','right'):
        reading=primitives.finger_contacts('seal',arm)
        if 'holding_contact' in reading:
            contacts[arm]=reading['holding_contact']
        else:
            jaw=primitives.env.last_info['robot_state'][arm+'_gripper']
            contacts[arm]=reading['bilateral'] and float(jaw)<=0.8
    arm=next((hand for hand,holding in contacts.items() if holding),
             'right' if scene['seal']['pose_wxyz'][0]>0 else 'left')
    stages=[]
    if before_grasp or not contacts[arm]:
        stages.extend([
            ('open_gripper',{}),
            ('grasp_actor',dict(actor='seal',options=dict(pre_grasp_dis=0.1,contact_point_id=[4,5,6,7]))),
            ('move_by_displacement',dict(options={'z':0.05})),
        ])
    stages.append(('place_actor',dict(actor='seal',target_actor='target',options=dict(pre_dis=pre_dis,constrain='auto'))))
    history=[]
    for action,params in stages:
        outcome=primitives.run_expert_stage(arm,action,**params)
        history.append(dict(action=action,**outcome))
        if outcome.get('native_success') or not outcome['completed']:break
    return dict(arm=arm,held_at_entry=contacts[arm],stages=history)
