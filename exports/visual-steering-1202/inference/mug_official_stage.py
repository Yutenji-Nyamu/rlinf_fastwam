"""Remaining place_actor call from RoboTwin hanging_mug.play_once, from a right-hand grasp."""


def recover(primitives):
    return primitives.run_expert_stage('right','place_actor',actor='mug',target_actor='rack',target_point=0,
        options=dict(functional_point_id=0,constrain='align',pre_dis=0.05,dis=-0.05,pre_dis_axis='fp'))
