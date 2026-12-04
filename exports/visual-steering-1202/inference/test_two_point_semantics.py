import copy,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'data'))
from point_semantics import apply_semantics
from visual_guidance import render_guidance

def test_target_is_cross_without_release_and_tool_grasp_retained():
    a=dict(task='beat_block_hammer',segments=[dict(start_frame=0,end_frame=3,arms=['left'],
        verified_events=[dict(arm='left',kind='grasp',native_frame=3)],operation_points=[]),
        dict(start_frame=4,end_frame=9,arms=['left'],verified_events=[],operation_points=[
            dict(arm='left',reference_frame=0,uv_normalized=[.5,.5],description='block target')])])
    apply_semantics(a,list(range(10)))
    assert a['segments'][1]['operation_points'][0]['semantic_role']=='target'
    assert a['segments'][1]['verified_events']==a['segments'][0]['verified_events']
    rgb=np.zeros((480,640,3),dtype=np.uint8)
    new=render_guidance(rgb,dict(schema='gr00t2-points-v1',event_points=[dict(arm='left',kind='target',uv=[100,100])]))
    old=render_guidance(rgb,dict(arm='left',release=[100,100]))
    np.testing.assert_array_equal(new,old)

def test_adjust_holding_goal_does_not_fabricate_release():
    a=dict(task='adjust_bottle',segments=[dict(start_frame=0,end_frame=9,arms=['right'],
        verified_events=[dict(arm='right',kind='grasp',native_frame=3)],operation_points=[])])
    events=copy.deepcopy(a['segments'][0]['verified_events'])
    apply_semantics(a,list(range(1,11)))
    assert a['segments'][0]['verified_events']==events
    assert a['segments'][0]['spatial_targets'][0]['native_frame']==10
    assert a['segments'][0]['spatial_targets'][0]['world_xyz']==[.25,-.12,.95]
    apply_semantics(a,list(range(1,11)),expert_demo=False)
    assert 'world_xyz' not in a['segments'][0]['spatial_targets'][0]
