from recovery_execution import executed_tool_spans, recorded_execution_evidence

def test_native_success_prevents_planned_lift_from_becoming_supervision():
    result={'return':{'results':[
        {'action':'approach left','data':"ToolResult(data={'executed_actions': 484, 'stop_reason': 'completed'}, images=[])"},
        {'action':'close left','data':"ToolResult(data={'executed_actions': 10, 'stop_reason': 'native_success'}, images=[])"},
        {'action':'lift left','error':'episode is terminal'}]}}
    got=executed_tool_spans(result,399)
    assert [(s['action'],s['start_frame'],s['end_frame']) for s in got['executed_tool_spans']]==[('approach left',399,882),('close left',883,892)]
    assert got['recorded_tool_actions']==494
    assert got['unconfirmed_or_unexecuted_calls'][0]['action']=='lift left'

def test_flat_result_uses_executed_count_even_when_native_success_is_incomplete():
    got=executed_tool_spans({'return':{'results':[{'action':'lower','executed_steps':57,'completed':False,'stop_reason':'native_success'}]}},1054)
    assert got['executed_tool_spans'][0]['end_frame']==1110

def test_official_teacher_steps_in_return_record():
    result={'return':{'record':[{'contacts':{'left':False}}, {'action':'lift_bread','result':{
        'executed':[{'kind':'move','steps':184}]}},{'action':'place_bread','result':{
        'executed':[{'kind':'move','steps':95},{'kind':'move','steps':27}]}}]}}
    spans=executed_tool_spans(result,50)
    assert spans['recorded_tool_actions']==306
    assert [(r['action'],r['start_frame'],r['end_frame']) for r in spans['executed_tool_spans']]==[
        ('lift_bread',50,233),('place_bread',234,355)]

def test_actual_policy_commands_split_on_point_changes_and_exclude_replayed_requests(tmp_path):
    first={'phase':'policy','instruction':'Task goal: place cup\nCurrent instruction: grasp cup',
           'requested_policy_guidance':{'event_points':[{'arm':'right','uv':[12,45]}]}}
    second={**first,'requested_policy_guidance':{'event_points':[{'arm':'right','uv':[40,21]}]}}
    rows=[first,first,second,{**second,'phase':'prefix_replay'},{**second,'phase':'teacher'}]
    spans=recorded_execution_evidence(tmp_path,rows)['recorded_policy_commands']
    assert [(s['start_frame'],s['end_frame']) for s in spans]==[(0,1),(2,2)]
    assert all(s['instruction']=='grasp cup' for s in spans)
    assert spans[1]['requested_guidance']==second['requested_policy_guidance']
def test_terminal_attempt_uses_the_successful_same_seed_rerun():
    import pytest
    from recovery_execution import terminal_attempt
    def frame(i,success=False):
        return dict(phase='policy',before_action_count=i,episode_status=dict(actual_seed=100051,take_action_cnt=i+1,eval_success=success))
    rows=[frame(i) for i in range(150)]+[frame(i,i==432) for i in range(433)]
    final,removed=terminal_attempt(rows)
    assert removed==150 and len(final)==433 and final[-1]['episode_status']['eval_success']
    assert terminal_attempt(final)==(final,0)
    with pytest.raises(ValueError):terminal_attempt([frame(0),frame(2,True)])
    rows[150]['episode_status']['actual_seed']=123
    with pytest.raises(ValueError):terminal_attempt(rows)
