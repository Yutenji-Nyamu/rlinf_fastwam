"""Compact only the agent's text view; keep recorded evidence and RGB unchanged."""
from copy import deepcopy

def compact_observation(data):
    state=data.get('state') if isinstance(data,dict) else None
    if not isinstance(state,dict) or 'task_name' not in state or 'step_idx' not in state:
        return data
    log=data.get('log') or state.get('log') or {}
    result=log.get('result',{})
    if isinstance(result,dict) and 'data' in result:result=result['data']
    robot=state.get('robot_state',{})
    out={k:data[k] for k in ('step','terminated','truncated','error','traceback','state_capture_error') if k in data}
    out.update(task_name=state['task_name'],task_language=state.get('task_language'),
        episode_status=state.get('episode_status'),view_specs=state.get('view_specs'),
        robot_state={k:robot[k] for k in ('left_gripper','right_gripper','left_tcp_pose','right_tcp_pose','qpos_target14') if k in robot},
        last_tool_result=result)
    return out

def install_compact_mcp_results():
    from rpent.planner.utils import http_mcp_server
    from rpent.tools import ToolResult
    original=http_mcp_server.mcp_result
    def compact(result):
        data=compact_observation(result.data)
        if data is result.data:return original(result)
        return original(ToolResult(data=data,images=result.images))
    http_mcp_server.mcp_result=compact

AGENT_OUTPUT_GUIDANCE=(
    'For MCP tool results emit text blocks with text(block.text) and image blocks with image(block); '
    'do not print or stringify an entire result containing base64 images. '
    'A robot tool may run for minutes. Set functions.exec yield_time_ms to 60000 and '
    'functions.wait yield_time_ms to 60000; await the same call instead of repeatedly querying state. '
    'Only inspect a new observation when the resident monitor returns. '
    'The compact observation retains native success, current TCP/grippers, view geometry and the tool trigger. '
    'Detailed recordings remain on disk and can be read if a concrete failure needs them.'
)
