"""CPU-only physical replay. No policy, renderer or camera. Match saved state at every action."""
import sys,os,json,time
from pathlib import Path
import numpy as np
if __name__!="__main__":raise RuntimeError("Run replay in its own CPU-only process")
os.environ.update(CUDA_VISIBLE_DEVICES="",NVIDIA_VISIBLE_DEVICES="none",
                  VK_ICD_FILENAMES="/dev/null",VK_DRIVER_FILES="/dev/null",RPENT_LAZY_CUROBO="1")
# Mirror the call sequence of camera initialization to preserve the clean reset RNG.
import sapien
import sapien.wrapper.urdf_loader as ur
from sapien.wrapper.actor_builder import ActorBuilder
from types import SimpleNamespace
from cabinet_experiment import B,read
from size_eval_episode import make_env,points
from size_solver_cache import enable
from size_screened_reset import setup_context
from cabinet_slots import touched
from size_runtime import EVALUATION
from robotwin.envs._base_task import Base_Task
def setup_scene(self,**kw):
    self.scene=sapien.Scene([sapien.physx.PhysxCpuSystem()])
    self.scene.set_timestep(kw.get('timestep',1/250))
    self.scene.add_ground(kw.get('ground_height',0),render=False)
    self.scene.default_physical_material=self.scene.create_physical_material(.5,.5,0.)
    self.direction_light_lst=[];self.point_light_lst=[]
class Empty:
    def __init__(self,*a,**k):pass
    def plan_grippers(self,now_val,target_val):
        return dict(num_step=200,per_step=(target_val-now_val)/200,result=np.linspace(now_val,target_val,200))
for attr in dir(ActorBuilder):
    if attr.startswith("add_") and "visual" in attr:setattr(ActorBuilder,attr,lambda self,*a,**kw:self)
sapien.render.RenderMaterial=ur.RenderMaterial=Empty
sapien.render.RenderTexture2D=ur.RenderTexture2D=Empty
import robotwin.envs._base_task as base
base.sapien_clear_cache=lambda:None
Base_Task.setup_scene=setup_scene
def init_cameras(self,**kw):
    from unittest.mock import MagicMock
    self.cameras=base.Camera(bias=self.table_z_bias,random_head_camera_dis=self.random_head_camera_dis,**kw)
    self.cameras.load_camera(MagicMock())
    self.scene.step()
Base_Task.load_camera=init_cameras
Base_Task._update_render=lambda self:None
from robots.robotwin import lazy_curobo
from robotwin.envs.robot import robot
lazy_curobo.install_lazy_curobo=lambda:None
robot.CuroboPlanner=Empty
from importlib import import_module
utils=import_module("robotwin.envs.utils.create_actor")
import inspect
src=inspect.getsource(utils.create_entity_box)
src=src[:src.index("    if texture_id is not None:")]+src[src.index("    entity.add_component(rigid_component)"):].replace("    entity.add_component(render_component)","")
exec(src,utils.__dict__)
def restore(seed):
    bank=read(B/'public/cabinet-train-origin192-v1.json')
    with setup_context(bank,seed,True):
        env=make_env('put_object_cabinet',"demo_clean",seed,os.environ["ROBOTWIN_ASSETS_PATH"],700)
        sub=env._sub_env(0)
        sub.reset(env_seed=seed)
        sub.task.get_info()
        env._initialize_native_evaluator_state(sub)
        sub.task.get_obs=lambda:{}
    sub=env._sub_env(0)
    return SimpleNamespace(sub=sub,task=sub.task,env=env)
VARIANT=os.environ.get('DRAWER_POLICY','base')
assert VARIANT in ('base','slot1-final')
ROOT=EVALUATION/f'cabinet-{VARIANT}-cabinet-train-origin192-v1/formal/A'
WORK=B/'size-ranking-1207/cabinet-cpu45'
if VARIANT!='base':WORK=WORK/VARIANT
WORK.mkdir(parents=True,exist_ok=True)
def main(seed):
    src=ROOT/f"seed-{seed}"
    if not os.environ.get("HOLD_AFTER") and (WORK/f"{seed}.npz").exists():return
    ep=restore(seed)
    task=ep.task
    assert np.max(np.abs(points(task)-np.array(read(src/'initial.json')['xyz'])))<1e-5
    contacts=touched(task,[task.object,task.cabinet])
    cabinet=[l.entity for l in task.cabinet.actor.get_links()]
    finger=[[j[0].child_link.entity for j in getattr(task.robot,side+"_gripper")] for side in ("left","right")]
    names={id(e):arm+str(i) for arm,h in zip(('L','R'),finger) for i,e in enumerate(h)}
    obj=getattr(task.object,"actor",task.object)
    print("loaded",seed,[e.name for e in cabinet],flush=True)
    with np.load(src/"scorer.npz")as f:data=f["step_xyz_tcp_grip_qpos"]
    rows=[];diff=[];rot=[];external=[];sep=[];drawer=[];track=[]
    initial=[e.pose.p[1] for e in cabinet]
    hold=int(os.environ.get("HOLD_AFTER","0"))
    freeze=os.environ.get("HOLD_ARM","left")
    if hold:assert VARIANT=="base" and seed==199 and 1<=hold<275 and freeze in ("left","right")
    axis=slice(0,7) if freeze=="left" else slice(7,14)
    for line in (src/"chunks.jsonl").read_text().splitlines():
        ch=json.loads(line)
        with np.load(src/f"input-{ch['start']:04}.npz")as f:actions=f["actions"][:ch['end']-ch['start']]
        for a in actions:
            if hold and len(rows)==hold-1:fixed=a[axis].copy()
            if hold and len(rows)>=hold:a[axis]=fixed
            task.take_action(a.astype(np.float64),action_type="qpos")
            state=ep.env._robot_state(ep.sub)
            actual=np.r_[points(task).ravel(),state["left_tcp_pose"][:3],state["right_tcp_pose"][:3],
                         state["left_gripper"],state["right_gripper"],state["qpos_target14"]]
            diff.append(float(np.abs(actual-data[len(rows),1:]).max()))
            rows.append(contacts())
            drawer.append(np.asarray(initial)-[e.pose.p[1] for e in cabinet])
            track.append(actual)
            if hold and len(rows)==275:
                assert max(diff[:hold])==0
                np.savez_compressed(WORK/f"hold-{seed}-{hold}-{freeze}.npz",mask=rows,state=track,drawer=drawer)
                return
            rot.append(task.object.get_pose().q)
            sep.append([np.linalg.norm(h[0].pose.p-h[1].pose.p) for h in finger])
            for c in task.scene.get_contacts():
                if not c.points:continue
                x,y=(v.entity for v in c.bodies)
                if y in cabinet:x,y=y,x
                if x not in cabinet or y in cabinet:continue
                other=names.get(id(y),'item' if y==obj else y.name)
                if 'table' in other.lower() or 'ground' in other.lower():continue
                external.append([len(rows),x.name,other])
        if len(rows)%250==0:print(seed,len(rows),max(diff),time.time(),flush=True)
        if not hold and max(diff)>1e-5:break
    print('result',seed,len(rows),max(diff),len(external),time.time(),flush=True)
    assert len(rows)==len(data) and max(diff)<=1e-5 and bool(task.eval_success)==bool(read(src/"result.json")["native_success"])
    np.savez_compressed(WORK/f"{seed}.npz",mask=rows,drawer=drawer,error=diff,quat=rot,sep=sep,external=np.array(external,dtype=str))

if __name__=="__main__":
    enable()

    for k in sys.argv[1:]:
        try:main(int(k))
        except Exception:
            import traceback
            traceback.print_exc()
            os._exit(1)
    os._exit(0)
