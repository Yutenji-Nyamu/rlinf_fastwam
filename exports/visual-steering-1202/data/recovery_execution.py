"""Expose executed recovery tool spans; planned source alone is not action evidence."""
import ast
import json
from pathlib import Path


def executed_tool_spans(result, prefix_actions):
    returned=result.get('return',{})
    calls=returned.get('results',[]) if isinstance(returned,dict) else []
    spans=[];not_executed=[];cursor=int(prefix_actions)
    for call in calls:
        data=call.get('data',call)
        if isinstance(data,str) and data.startswith('ToolResult(data='):
            try:data=ast.literal_eval(data[len('ToolResult(data='):].rsplit(', images=',1)[0])
            except (ValueError,SyntaxError):data={}
        if not isinstance(data,dict):data={}
        count=int(data.get('executed_actions',data.get('executed_steps',0)) or 0)
        name=call.get('action','unnamed')
        if count>0:
            spans.append(dict(action=name,start_frame=cursor,end_frame=cursor+count-1,
                              executed_actions=count,stop_reason=data.get('stop_reason')))
            cursor+=count
        else:not_executed.append(dict(action=name,error=call.get('error'),has_confirmed_actions=False))
    return dict(executed_tool_spans=spans,unconfirmed_or_unexecuted_calls=not_executed,
                recorded_tool_actions=cursor-int(prefix_actions))


def recorded_execution_evidence(run,records):
    phase_spans=[]
    for i,record in enumerate(records):
        if not phase_spans or phase_spans[-1]['phase']!=record['phase']:
            phase_spans.append(dict(phase=record['phase'],start_frame=i,end_frame=i))
        else:phase_spans[-1]['end_frame']=i
    evidence=dict(recorded_phase_spans=phase_spans,
                  rule='Label only recorded executed actions. Native success can stop the program before later planned calls.')
    commands=[]
    for frame, record in enumerate(records):
        if record['phase'] != 'policy' or not record.get('instruction'):
            continue
        instruction=record['instruction'].partition('\nCurrent instruction:')[2].strip() or record['instruction']
        guidance=record.get('requested_policy_guidance')
        if (commands and commands[-1]['end_frame']==frame-1 and commands[-1]['instruction']==instruction
                and commands[-1]['requested_guidance']==guidance):
            commands[-1]['end_frame']=frame
        else:
            commands.append(dict(start_frame=frame,end_frame=frame,instruction=instruction,requested_guidance=guidance))
    if commands:
        evidence['recorded_policy_commands']=commands
    teacher=next((s for s in phase_spans if s['phase']=='teacher'),None)
    path=Path(run)/'teacher-program-result.json'
    if teacher and path.exists():
        evidence.update(executed_tool_spans(json.loads(path.read_text()),teacher['start_frame']))
        evidence['tool_counts_match_recorded_teacher']=evidence['recorded_tool_actions']==teacher['end_frame']-teacher['start_frame']+1
    return evidence
