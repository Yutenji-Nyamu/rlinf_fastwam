"""Drawer phase transitions shared by segmentation and the privileged policy harness."""
from math import dist
import numpy as np

PHASES=("grasp","open","place")
OPPOSITE={"left":"right","right":"left"}


class Drawer:
    """One decision after an executed action, before requesting another chunk."""
    def __init__(self,arm,marked=False):
        self.arm=arm
        self.other=OPPOSITE[arm]
        self.active="grasp"
        self.marked=marked
        self.contact_y=None
        self.done=[]
        self.events=[]
        self.miss=0
        self.released=False

    def keys(self):
        return (["mark_"+self.active] if self.marked else [])+["subtask_"+self.active,"task"]

    def transition(self,t,phase,why):
        self.events.append(dict(step=int(t),previous=self.active,active=phase,kind=why))
        self.active=phase
        self.done=list(PHASES[:PHASES.index(phase)])
        self.miss=0
        self.released=False
        if phase!="open":self.contact_y=None
        return True

    def advance(self,t,grip,other_grip,tip,other_tip,*,obj=None,travel=None,near_handle=True,inside=False):
        # Demonstrations have no per-frame object pose. Online the simulator can
        # reject closures made away from the object or pulls without drawer travel.
        near=obj is None or dist(obj,tip)<.080
        if self.active=="grasp":
            if grip<=.5 and near:
                if travel is not None and travel>=.125:
                    return self.transition(t,"place","regrasp_open_drawer")
                return self.transition(t,"open","object_grip")
            return False
        if self.active=="place" and grip>.5 and inside:
            self.released=True
            self.miss=0
            return False
        if grip>.5 or not near:
            self.miss+=1
            if self.miss>=4 and not inside:
                return self.transition(t,"grasp","lost_object")
            return False
        self.miss=0
        if self.active=="open":
            if travel is not None and travel>=.15 and other_grip>.5:
                return self.transition(t,"place","drawer_stays_open")
            if (self.contact_y is not None and travel is not None and travel<.10 and
                    not near_handle and self.contact_y-other_tip[1]>=.145):
                self.contact_y=None
                self.events.append(dict(step=int(t),kind="handle_slipped"))
                return self.marked
            if other_grip>.5:
                if self.contact_y is not None:
                    self.contact_y=None
                    self.events.append(dict(step=int(t),kind="lost_handle"))
                    return self.marked
                return False
            if self.contact_y is None and near_handle:
                self.contact_y=float(other_tip[1])
                self.events.append(dict(step=int(t),kind="handle_grip"))
                return self.marked
            if self.contact_y is not None and self.contact_y-other_tip[1]>=.145 and (travel is None or travel>=.10):
                return self.transition(t,"place","drawer_open")
            if travel is not None and travel>=.15:
                return self.transition(t,"place","drawer_open_absolute")
        elif travel is not None and travel<.075 and not inside:
            return self.transition(t,"open","drawer_closed")
        return False


def directive(arm,phase,handle_closed,release,anchors):
    other=OPPOSITE[arm]
    if phase=="grasp":
        return f"Grasp the object with the {arm} arm.",[(arm,"source",anchors["object"])]
    if phase=="open":
        if handle_closed:
            return f"Pull the drawer open with the {other} arm while holding the object with the {arm} arm.",[(other,"target",anchors["pull"])]
        return f"Keep the object in the {arm} gripper and grasp the drawer handle with the {other} arm.",[(other,"source",anchors["handle"])]
    if release:
        return "Let the object settle inside the open drawer.",[]
    return f"Lift the object with the {arm} arm, lower it into the open drawer and release it.",[(arm,"target",anchors["place"])]


def cue(router,goal,anchors,project,shape,renderer):
    text,commands=directive(router.arm,router.active,router.contact_y is not None,router.released,anchors)
    points=[dict(arm=a,kind=k,uv=list(map(float,project(x)))) for a,k,x in commands]
    guidance=renderer.normalize_guidance(dict(schema="gr00t2-points-v1",event_points=points),shape)
    text=" ".join(s for s in (text,renderer.guidance_language_hint(guidance)) if s)
    return f"Task goal: {goal}\nCurrent instruction: {text}",guidance


def handle_position(task):
    # The two official grasp poses refer to the same bar, in opposing orientations.
    return np.mean([np.asarray(task.cabinet.get_contact_point(i)[:3]) for i in (0,1)],axis=0)


class CabinetSlots(Drawer):
    def __init__(self,task,arm,marked):
        super().__init__(arm,marked)
        self.task=task
        self.origin=np.array(task.cabinet.get_functional_point(0)[:3])
        self.bar=handle_position(task)
        self.relative=self.bar-self.origin

    def update(self,step,xyz,before,state):
        return advance_world(self,step,xyz,self.origin,state[self.arm+"_gripper"],state[self.other+"_gripper"],
                             state[self.arm+"_tcp_pose"][:3],state[self.other+"_tcp_pose"][:3],self.relative)

    def guidance(self,goal,meta,shape):
        from robots.robotwin import visual_guidance as renderer
        K=np.asarray(meta["intrinsic_K"])
        E=np.asarray(meta["extrinsic_cv"])[:3]
        def project(x):
            pixel=K@(E@np.r_[x,1.])
            if pixel[2]<=0:raise ValueError("Behind camera")
            return pixel[:2]/pixel[2]
        obj=np.array(self.task.object.get_pose().p)
        dest=np.array(self.task.cabinet.get_functional_point(0)[:3])
        anchors=dict(object=obj+[0.,0.,.03],handle=dest+self.relative,
                     pull=self.bar+[0.,-.16,0.],place=dest+[0.,0.,.14])
        return cue(self,goal,anchors,project,shape,renderer)


def advance_world(router,t,xyz,origin,g,h,tip,other_tip,relative):
    obj,dest=xyz
    travel=origin[1]-dest[1]
    inside=bool(np.all(np.abs(obj[:2]-dest[:2])<.05) and obj[2]>dest[2]-.025)
    near=dist(other_tip,dest+relative)<.075
    return router.advance(t,g,h,tip,other_tip,obj=obj,travel=travel,near_handle=near,inside=inside)
