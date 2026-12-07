"""Check the teacher's sampling hook against the installed RoboTwin physics loop on CPU."""
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from unittest.mock import patch
import ast
from importlib.util import find_spec
import numpy as np
from size_dev_teacher import SizeTeacher

# This native method has no GPU imports. Load it directly from the installed
# module so an offline sampling check does not initialize the SAPIEN renderer.
source=Path(find_spec("robotwin").submodule_search_locations[0])/"envs/_base_task.py"
klass=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.ClassDef) and n.name=="Base_Task")
method=next(n for n in klass.body if isinstance(n,ast.FunctionDef) and n.name=="take_dense_action")
native={}
exec(compile(ast.Module(body=[method],type_ignores=[]),str(source),"exec"),native)

class Scene:
    def __init__(self):
        self.n=0
    def step(self):
        self.n+=1


class Task:
    def __init__(self):
        self.scene=Scene()
        self.robot=SimpleNamespace(set_arm_joints=lambda q,v,arm:None)
        self.save_freq=None
        self.need_plan=True
        self.render_freq=0
        self.take_action_cnt=10
        self.step_lim=200
        self.eval_success=False
        self.plan_success=True
    def check_success(self):
        return self.scene.n>=33
    def _take_picture(self):
        pass
    def _update_render(self):
        pass
    def move(self,control):
        return native["take_dense_action"](self,control)


task=Task()
env=SimpleNamespace(_robot_state=lambda sub:{"qpos_target14":np.full(14,task.scene.n),"left_gripper":1},
                    _episode_status=lambda sub:{"eval_success":task.eval_success})
rows=[]
def record(path,active,i,before,action,after,status):
    rows.append((i,before,int(action[0]),status["eval_success"]))
with TemporaryDirectory() as folder:
    teacher=SizeTeacher(env,SimpleNamespace(task=task),None,{},Path(folder))
    teacher.active={"arm":"left","stage":"move_by_displacement"}
    command={"left_arm":{"position":np.zeros((33,6)),"velocity":np.ones((33,6))},
             "right_arm":None,"left_gripper":None,"right_gripper":None}
    with (patch("robots.robotwin.recovery_capture.capture_before",side_effect=lambda *args:task.scene.n),
          patch("robots.robotwin.recovery_capture.record_step",side_effect=record)):
        teacher.execute_official(command)
assert rows==[(10,0,1,False),(11,1,16,False),(12,16,31,False),(13,31,33,True)]
assert type(task.scene) is Scene and task.save_freq is None and task.take_action_cnt==14
print("Installed native loop: 33 physics ticks, 4 aligned before/action pairs, native success on the last tick")
