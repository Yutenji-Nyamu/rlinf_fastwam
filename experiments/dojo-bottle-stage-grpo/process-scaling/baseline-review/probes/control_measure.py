"""Apply three upstream methods inside the controlled simulation child and sample dispatched targets."""
import ast
from functools import wraps
import json
import os
from pathlib import Path
import time

def activate():
    if os.environ["DOJO_AB_VARIANT"]!="control-on":
        return
    from env.robot_manager import robot_manager
    root=Path(__file__).parent
    code=(root/"robot_manager_control.py").read_text()
    klass=next(node for node in ast.parse(code).body if isinstance(node,ast.ClassDef) and node.name=="RobotManager")
    names={"get_joint","get_end_effector_real_val","control_robot"}
    selected=[item for item in klass.body if isinstance(item,ast.FunctionDef) and item.name in names]
    assert len(selected)==len(names)
    definitions=ast.Module(body=selected,type_ignores=[])
    scope={**vars(robot_manager),"_CONTROL_STATE_REUSE":True}
    exec(compile(definitions,str(root/"robot_manager_control.py"),"exec"),scope)
    for name in names:
        setattr(robot_manager.RobotManager,name,scope[name])

def instrument(loop):
    manager=loop.env.robot_manager
    reset=loop.reset
    def attach(*args,**kw):
        reply=reset(*args,**kw)
        if getattr(manager,"_paired_target_probe",False):
            return reply
        manager._paired_target_probe=True
        outputs=[]
        for idx,robot in enumerate(manager.robot_list):
            if robot.robot_type=="arm":
                outputs.append((robot.arm_name, manager.robot_key[idx]))
        targets={};totals={"calls":0,"control_s":0.0}
        path=loop.output/"control-targets.json"
        old=manager.control_robot
        steps={1,11,101,501,2001,5001}
        def sampled(*a,**k):
            totals["calls"]+=1
            call=totals["calls"]
            hooks=[]
            if call in steps:
                targets[str(call)]=[]
                def spy(fn,label,kind):
                    @wraps(fn)
                    def recorded(value,*v,**opts):
                        def numbers(t):
                            if hasattr(t,"detach"):t=t.detach().cpu()
                            return t.tolist() if hasattr(t,"tolist") else list(t)
                        targets[str(call)].append(dict(arm=str(label),setter=kind,joints=numbers(opts["joint_ids"]),
                                envs=numbers(opts["env_ids"]),value=numbers(value)))
                        return fn(value,*v,**opts)
                    return recorded
                for label,arm in outputs:
                    for kind in ("set_joint_position_target","set_joint_velocity_target"):
                        before=getattr(arm,kind);hooks.append((arm,kind,before))
                        setattr(arm,kind,spy(before,label,kind))
            clock=time.perf_counter()
            try:
                return old(*a,**k)
            finally:
                totals["control_s"]+=time.perf_counter()-clock
                for obj,name,fn in hooks:setattr(obj,name,fn)
        manager.control_robot=sampled
        step=loop.step
        def save_result(*a,**k):
            result=step(*a,**k)
            data={"mode":os.environ["DOJO_AB_VARIANT"],"devices":[str(arm.data.joint_pos.device) for _,arm in outputs],"targets":targets,**totals}
            tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(data));tmp.replace(path)
            return result
        loop.step=save_result
        return reply
    loop.reset=attach
