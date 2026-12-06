import json
from natural_failure_pipeline import recovery_feedback,teacher_route_unavailable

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
