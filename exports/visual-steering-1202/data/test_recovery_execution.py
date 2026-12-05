from recovery_execution import executed_tool_spans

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
