"""Replay command preparation on a stationary robot; discard both shadow outputs."""
from copy import deepcopy
import json
from time import perf_counter

def install(loop):
    if not loop.output.name.endswith("p0"):return
    manager=loop.env.robot_manager
    controls=manager.control_manager
    original_step=loop.step
    calls=0
    def step(request):
        nonlocal calls
        calls+=1
        if calls!=2:return original_step(request)
        original_fill=controls.update_current_missing_ctrl_info
        update=controls.update_prev_control
        rows=[]
        def encode(value):
            if isinstance(value,dict):return {key:encode(v) for key,v in value.items()}
            if isinstance(value,(tuple,list)):return [encode(v) for v in value]
            return value.tolist() if hasattr(value,"tolist") else value
        def fill(idx,meta):
            if len(rows)>=8:return original_fill(idx,meta)
            before=controls.prev_control[idx]
            real_read=manager.get_end_effector_real_val
            result={}
            try:
                for mode in (("direct","cache") if idx%2==0 else ("cache","direct")):
                    cache={}
                    actual_reads=0
                    def read(robot,env_idx_list=None):
                        nonlocal actual_reads
                        key=(id(robot),tuple(env_idx_list or ()))
                        if mode=="cache" and key in cache:return cache[key]
                        result=real_read(robot,env_idx_list=env_idx_list)
                        actual_reads+=1
                        cache[key]=result
                        return result
                    controls.prev_control[idx]=deepcopy(before)
                    manager.get_end_effector_real_val=read
                    tick=perf_counter()
                    command=original_fill(idx,meta)
                    update(idx,command)
                    elapsed=perf_counter()-tick
                    result[mode]=(encode(command.control_info_dict),encode(controls.prev_control[idx]),actual_reads,elapsed)
                rows.append(dict(lane=idx,targets_equal=result["direct"][0]==result["cache"][0],
                     stored_equal=result["direct"][1]==result["cache"][1],direct_reads=result["direct"][2],
                     cached_reads=result["cache"][2],direct_ms=1000*result["direct"][3],cached_ms=1000*result["cache"][3]))
            finally:
                controls.prev_control[idx]=before
                manager.get_end_effector_real_val=real_read
            return original_fill(idx,meta)
        controls.update_current_missing_ctrl_info=fill
        try:return original_step(request)
        finally:
            controls.update_current_missing_ctrl_info=original_fill
            (loop.output/"gripper-shadow.json").write_text(json.dumps(rows))
    loop.step=step
