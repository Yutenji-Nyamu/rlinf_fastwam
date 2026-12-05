"""Regression cases from natural plate episodes 100028 and 100005."""
from review_destination_points import matches_plate_evidence, simple_plate_arm


def route(u,task='place_container_plate',plate=True):
    events=[dict(arm='right',kind='grasp',native_frame=62),dict(arm='right',kind='release',native_frame=136)]
    stages=[dict(start_frame=0,end_frame=62,arms=['right'],verified_events=events[:1]),
            dict(start_frame=63,end_frame=136,arms=['right'],verified_events=events),
            dict(start_frame=137,end_frame=139,arms=[],verified_events=[])]
    targets={f:({'plate/functional:0':[0,0,1]} if plate else {}) for f in (0,63)}
    return simple_plate_arm(dict(name=task,native_format='recorded_npz'),stages,range(140),targets,
                            [dict(arm='right',outside=False,uv_normalized=[u,.43])],(480,640,3))


def test_low_requires_a_full_visible_disc_and_known_plate_center():
    assert route(.965865)=='right'
    assert route(.011313) is None
    assert route(.965865,plate=False) is None
    assert route(.965865,task='handover_block') is None


def test_low_must_consume_source_and_preserve_the_receiver():
    source=dict(arm='right',source_mode='recorded_grasp',target_mode='sim_point',target_point_id='plate/functional:0')
    held={**source,'source_mode':'none'}
    rows=[dict(segment=i,unresolved=False,arms=arms) for i,arms in enumerate(([source],[held],[]))]
    assert matches_plate_evidence({'segments':rows},'right',3)
    held['source_mode']='recorded_grasp'
    assert not matches_plate_evidence({'segments':rows},'right',3)
    held.update(source_mode='none',target_point_id='container/functional:0')
    assert not matches_plate_evidence({'segments':rows},'right',3)
