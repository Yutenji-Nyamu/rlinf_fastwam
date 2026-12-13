"""Interrupt once, at the same policy boundary used for teacher collection."""
from math import hypot
from cabinet_slots import OPEN_TRAVEL_M, touched

LIFT=.12


def inside(dx, dy, height):
    """Only the geometric part of check_success, in metres."""
    return abs(dx) < .05 and abs(dy) < .05 and .007 < height < .12


class FirstFault:
    """One alert per episode. Update once per executed action in the left-object split.

    No seed, future states, annotations or outcome are inputs. The first event is latched.
    """
    def __init__(self, initial_xyz):
        self.start = initial_xyz
        self.closed_at = None
        self.carried = False
        self.slip = self.unsettled = 0
        self.alert = None

    def update(self, step, obj, target, tip, opening, two_fingers):
        if self.alert:
            return None
        x, y, z = obj
        x0, y0, z0 = self.start
        dx, dy = x - target[0], y - target[1]
        wide = max(abs(dx), abs(dy))
        event = None
        if self.closed_at is None:
            if hypot(x - x0, y - y0) >= .06:
                event = 'pushed'
            if opening <= .5:
                self.closed_at = (tip[2], z)
        if self.closed_at is not None and not self.carried:
            hand0, object0 = self.closed_at
            if opening <= .5 and two_fingers and z - object0 > .025:
                self.carried = True
            elif opening <= .5 and tip[2] - hand0 >= .04 and z - object0 < .025:
                event = 'empty_lift'
        if self.carried:
            lost = opening <= .2 and not two_fingers and wide >= .05
            self.slip = self.slip + 1 if lost else 0
            missed = opening > .8 and not inside(dx, dy, z - z0)
            self.unsettled = self.unsettled + 1 if missed else 0
            if self.slip >= 2:
                event = 'carry_lost'
            elif opening > .2 and not two_fingers and wide > .10 and z - z0 < .12:
                event = 'released_outside'
            elif self.unsettled >= 5:
                event = 'settled_off_center'
        if event:
            self.alert = (int(step), event)
            return self.alert
        return None


class RecoveryRoute:
    def __init__(self, obj, drawer):
        self.watch=FirstFault(obj)
        self.drawer_y=float(drawer[1])
        self.active=False
        self.done=[]
        self.events=[]
        self.decided=False
        self.closed_z=None
        self.held=0

    def keys(self):
        return ["regrasp","task"] if self.active else ["task"]

    def observe(self, step, obj, drawer, tip, opening, both):
        if not self.decided:
            self.watch.update(step,obj,drawer,tip,opening,both)
            if step%50 or not self.watch.alert:
                return False
            self.decided=True
            at,cause=self.watch.alert
            if cause not in ("pushed","empty_lift"):
                return False
            if obj[2] < self.watch.start[2]-.10:
                self.events.append(dict(step=int(step),at=at,kind="off_table"))
                return False
            self.active=True
            self.events.append(dict(step=int(step),at=at,kind=cause))
            return True
        if not self.active:
            return False
        if opening>.5 or not both:
            self.closed_z=None
            self.held=0
        else:
            if self.closed_z is None:
                self.closed_z=float(obj[2])
            self.held+=1
        if (self.held>=2 and self.drawer_y-drawer[1]>=OPEN_TRAVEL_M
                and obj[2]-self.closed_z>=LIFT):
            self.active=False
            self.done.append("regrasp")
            self.events.append(dict(step=int(step),kind="lifted"))
            return True
        return False


class RegraspSlots(RecoveryRoute):
    def __init__(self,task):
        super().__init__(task.object.get_pose().p.copy(),task.cabinet.get_functional_point(0)[:3])
        self.read_contacts=touched(task,[task.object,task.cabinet])
        self.contacts=[]

    def update(self,step,xyz,before,state):
        if self.decided and not self.active:return False
        bits=self.read_contacts()
        self.contacts.append([int(bits[0,0]),int(bits[1,1])])
        return self.observe(step,xyz[0],xyz[1],state["left_tcp_pose"][:3],
                            state["left_gripper"],bool(bits[0,0]==3))
