"""Second recovery prompt. Observe the issued action chunk, never a future state."""
from math import dist
from cabinet_regrasp_slots import RegraspSlots
from cabinet_slots import OPEN_TRAVEL_M

def carrying(open_m,rise):
    return open_m>=OPEN_TRAVEL_M and rise>.08

def wants_release(obj,target,tip,initial,opening,both,remaining):
    if not both or not len(remaining) or opening>.15:return False
    if not carrying(initial[1][1]-target[1],obj[2]-initial[0][2]):return False
    if obj[0]-target[0]>=-.10 or dist(obj,tip)>.10:return False
    # Confirm intended opening from the same already issued action chunk.
    jaw=remaining[:6,6]
    return float(jaw[0])-opening>.02 and float(jaw.max())>=.20

class RecenterSlots(RegraspSlots):
    def __init__(self,task):
        super().__init__(task)
        self.initial=[self.watch.start,task.cabinet.get_functional_point(0)[:3].copy()]
        self.center=False
    def keys(self):
        return ["recenter","task"] if self.center else super().keys()
    def advance(self,step,xyz,state,both,remaining):
        if self.center:return False
        if self.observe(step,xyz[0],xyz[1],state["left_tcp_pose"][:3],state["left_gripper"],both):return True
        if self.active or not len(remaining):return False
        if wants_release(xyz[0],xyz[1],state["left_tcp_pose"][:3],self.initial,
                         state["left_gripper"],both,remaining):
            self.center=True
            self.events.append(dict(step=step,kind="recenter",dx_mm=round(float(xyz[0,0]-xyz[1,0])*1000)))
            return True
        return False
    def update_with_plan(self,step,xyz,previous,state,remaining):
        bits=self.read_contacts()
        self.contacts.append([int(bits[0,0]),int(bits[1,1])])
        return self.advance(step,xyz,state,bits[0,0]==3,remaining)
