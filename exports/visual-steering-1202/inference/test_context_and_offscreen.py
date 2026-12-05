"""Keep semantic truth and execution feedback across compact/edge presentation."""
import copy
import numpy as np
from agent_observation import compact_observation
from visual_guidance import normalize_guidance,render_guidance,guidance_language_hint,attach_guidance

def test_offscreen_target_retains_raw_coordinate_and_trains_same_hint():
    raw=dict(schema='gr00t2-points-v1',event_points=[dict(arm='right',kind='target',uv=[400,-20])])
    rgb=np.zeros((240,320,3),dtype=np.uint8)
    g=normalize_guidance(raw,rgb.shape)
    assert g['event_points'][0]['uv']==[400,-20]
    assert g['event_points'][0]['edge_direction']=='top-right'
    assert render_guidance(rgb,g).sum()>0
    assert normalize_guidance(g,rgb.shape)==g
    obs={'views':{'head':{'rgb':rgb}},'task_language':'Hold the bottle.'}
    result=attach_guidance(obs,instruction='Lift and keep holding.',guidance=raw)
    assert guidance_language_hint(g) in result['task_language']
    assert obs['task_language']=='Hold the bottle.'

def test_compact_observation_keeps_failure_and_monitor_evidence():
    native={'trigger':'monitor','monitor_decision':{'trigger':True,'reason':'release'},'task_success':False}
    source={'step':4,'state':{'step_idx':4,'task_name':'handover_mic','task_language':'Transfer.',
        'robot_state':{'left_gripper':1.,'right_gripper':0.,'qpos_target14':[0.]*14,'unused':'large'},
        'episode_status':{'eval_success':False},'view_specs':{'head':{'image_shape':[240,320]}},
        'log':{'command':{'code':'long repeated function'},'result':{'data':native}}},'error':'test'}
    before=copy.deepcopy(source);out=compact_observation(source)
    assert out['last_tool_result']==native and out['error']=='test'
    assert out['robot_state']['right_gripper']==0. and out['episode_status']['eval_success'] is False
    assert source==before and 'unused' not in out['robot_state']
    assert compact_observation({'registered':True})=={'registered':True}
