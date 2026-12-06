"""Resume RoboTwin stamp_seal.play_once from the observed grasp, using native task geometry."""


def recover(primitives):
    return run_from_state(primitives)


def run_from_state(primitives,*,before_grasp=False):
    scene=primitives.expert_scene()
    contacts={arm:primitives.finger_contacts('seal',arm)['bilateral'] for arm in ('left','right')}
    arm=next((hand for hand,holding in contacts.items() if holding),
             'right' if scene['seal']['pose_wxyz'][0]>0 else 'left')
    stages=[]
    if before_grasp or not contacts[arm]:
        stages.extend([
            ('open_gripper',{}),
            ('grasp_actor',dict(actor='seal',options=dict(pre_grasp_dis=0.1,contact_point_id=[4,5,6,7]))),
            ('move_by_displacement',dict(options={'z':0.05})),
        ])
    stages.append(('place_actor',dict(actor='seal',target_actor='target',options=dict(pre_dis=0.1,constrain='auto'))))
    history=[]
    for action,params in stages:
        outcome=primitives.run_expert_stage(arm,action,**params)
        history.append(dict(action=action,**outcome))
        if outcome.get('native_success') or not outcome['completed']:break
    return dict(arm=arm,held_at_entry=contacts[arm],stages=history)
