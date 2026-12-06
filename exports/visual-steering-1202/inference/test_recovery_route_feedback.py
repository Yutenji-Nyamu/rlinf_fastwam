import json
from natural_failure_pipeline import recovery_feedback,recovery_infrastructure_error,teacher_route_unavailable

def test_env_reset_timeout_before_first_robot_action_is_infrastructure(tmp_path):
    (tmp_path/'error.json').write_text(json.dumps({'error':'RuntimeError: [env] wait / client connect failed: env.reset: HTTP request failed: timed out'}))
    assert recovery_infrastructure_error(tmp_path)=='env_reset_timeout'
    (tmp_path/'teacher_program.executed.py').write_text('pass')
    assert recovery_infrastructure_error(tmp_path) is None

def test_route_outage_can_be_deferred_only_before_a_candidate(tmp_path):
    (tmp_path/'teacher-generation.log').write_text('workspace routing discovery failed')
    assert teacher_route_unavailable(tmp_path)
    (tmp_path/'teacher_program.executed.py').write_text('def recover(primitives): pass')
    assert not teacher_route_unavailable(tmp_path)

def test_next_attempt_receives_the_actual_primitive_failure(tmp_path):
    (tmp_path/'teacher.py').write_text('def recover(primitives): pass')
    evidence={'stage':'approach','plan_failed':True,'reason':'no IK solution'}
    (tmp_path/'teacher-program-result.json').write_text(json.dumps({'return':[evidence]}))
    feedback=recovery_feedback(tmp_path,{'successful_teacher_candidate':False,'final_status':{'eval_success':False}})
    assert feedback['execution_result']==[evidence]
    (tmp_path/'teacher-program-result.json').write_text(json.dumps({'return':{'steps':[evidence],'trace':[0]*3000}}))
    assert recovery_feedback(tmp_path,{})['execution_issues']==[evidence]

def test_next_program_receives_native_stamp_distances(tmp_path):
    from contextlib import nullcontext
    from types import SimpleNamespace
    import pytest
    from robots.robotwin.env_server import RoboTwinEnvFacade
    def actor(x,y):
        return SimpleNamespace(get_pose=lambda:SimpleNamespace(p=[x,y,.8]))
    robot=SimpleNamespace(is_left_gripper_open=lambda:True,is_right_gripper_open=lambda:False)
    sub=SimpleNamespace(lock=nullcontext(),task=SimpleNamespace(seal=actor(.10,.04),target=actor(.12,.035),robot=robot))
    facade=SimpleNamespace(_env=SimpleNamespace(_sub_env=lambda _:sub),_metadata={'task_name':'stamp_seal'})
    result=RoboTwinEnvFacade.recovery_goal_outcome(facade)
    assert result['target_minus_seal_xy_mm']==pytest.approx([20,-5])
    assert result['left_gripper_open'] and not result['right_gripper_open']
    (tmp_path/'native-goal-diagnostic.json').write_text(json.dumps(result))
    assert recovery_feedback(tmp_path,{})['previous_final_goal_measurement']==result
    facade._metadata['task_name']='handover_block'
    sub.task=SimpleNamespace(box=SimpleNamespace(get_functional_point=lambda i,s:SimpleNamespace(p=[.12,.03,.85])),
        target_box=SimpleNamespace(get_functional_point=lambda i,s:SimpleNamespace(p=[.10,.04,.80])),
        is_right_gripper_open=lambda:True)
    result=RoboTwinEnvFacade.recovery_goal_outcome(facade)
    assert result['target_minus_block_xyz_mm']==pytest.approx([-20,10,-50])
    assert result['right_gripper_open'] and result['xyz_tolerance_mm']==[30,30,10]
