"""Per-episode sorting prompt routing. Observers provide object and release evidence."""
from math import dist, isfinite

OBJECTS = ("small", "middle", "large")
SLOT_X = {"small": .085, "middle": .015, "large": -.095}


def release_edge(before, after):
    return before <= .5 < after


def official_slot(name, xy, margin=0.):
    return (xy is not None and abs(xy[0]-SLOT_X[name]) <= .042 + margin
            and -.245 - margin <= xy[1] <= -.065 + margin)


class SortingSlots:
    def __init__(self, order=OBJECTS):
        if len(order) != 3 or set(order) != set(OBJECTS):
            raise ValueError("A sorting plan must name each block once")
        self.order = tuple(order)
        self.done = []
        self.pending = None
        self.last_seen = None
        self.marked = False
        self.recovery = None

    @property
    def active(self):
        return next((name for name in self.order if name not in self.done), None)

    def keys(self):
        names = ["task"]
        if self.active:
            names.insert(0, "subtask_" + self.active)
            if self.marked:
                names.insert(0, "mark_" + self.active)
            if self.recovery:
                names.insert(0, "recovery_" + self.recovery)
        return tuple(names)

    def select_object(self, name):
        if name not in OBJECTS or name in self.done:
            raise ValueError("Only an unfinished, named block can be selected")
        if name != self.active:
            self.order = (name, *(n for n in self.order if n != name))
            self.pending = self.last_seen = self.recovery = None
            self.marked = False

    def begin_recovery(self, behavior):
        if self.active is None or not behavior or not behavior.replace("_","").isalnum():
            raise ValueError("A corrective prompt needs an active object and a behavior")
        self.recovery = behavior

    def end_recovery(self):
        self.recovery = None

    def begin_candidate(self, name, step, evidence):
        if name == self.active and name is not None:
            self.pending = (name, step)
            self.pending_evidence = evidence
            self.last_seen = None

    def released(self, name, step):
        self.begin_candidate(name,step,"gripper_open")

    def observe_placement(self, step, name, xyz, supported, target_ok):
        if not self.pending or self.pending[0] != name or step <= self.pending[1]:
            return False
        if not (supported and target_ok and xyz is not None and len(xyz) == 3 and all(map(isfinite, xyz))):
            self.last_seen = None
            return False
        old = self.last_seen
        self.last_seen = (step, tuple(xyz))
        if not old or not 0 < step-old[0] <= 25 or dist(old[1], xyz) > .015:
            return False
        self.last_confirmation = (self.pending[1],self.pending_evidence)
        self.done.append(name)
        self.pending = self.last_seen = None
        self.marked = False
        self.recovery = None
        return True


class VisualSlotSchedule(SortingSlots):
    """Trust only a held identity observed on this arm, and a visible stable placement."""
    def __init__(self, order=OBJECTS):
        super().__init__(order)
        self.held = {}
        self.start_position = {}
        self.opened = {}
        self.initial_z = {}
        self.tcp = {}

    def gripper_step(self, step, before, after, tcp=None):
        self.tcp = tcp or {}
        for arm in ("left", "right"):
            if release_edge(before[arm], after[arm]):
                held = self.held.pop(arm, None)
                self.opened[arm] = (step, (tcp or {}).get(arm), held)
                self.released(held, step)
            elif before[arm] > .5 >= after[arm]:
                self.opened.pop(arm, None)

    def visual_step(self, step, blocks, held, grip):
        for name, item in blocks.items():
            pos = item.get("world_xyz")
            if step == 0 and item.get("visible") and pos is not None:
                self.initial_z[name] = pos[2]
                self.start_position[name] = tuple(pos)
        for arm, name in held.items():
            if grip[arm] <= .5:
                if name is None:
                    self.held.pop(arm, None)
                else:
                    self.held[arm] = name
                    if self.pending and self.pending[0] == name and step > self.pending[1]:
                        self.pending = self.last_seen = None
        name = self.active
        if self.pending is None and name is not None:
            item = blocks.get(name,{})
            pos = item.get("world_xyz") if item.get("visible") else None
            origin = self.start_position.get(name)
            if pos is not None and origin is not None and dist(pos,origin) > .045:
                # The grasp can be occluded. An actual opening beside the identified,
                # displaced cube can associate the release without guessing its identity.
                for arm,(opened,tcp,held) in self.opened.items():
                    if (grip[arm] > .5 and held in (None,name) and 0 < step-opened <= 100 and
                            tcp is not None and dist(tcp[:2],pos[:2]) < .060 and abs(tcp[2]-pos[2]) < .09):
                        self.released(name, opened)
                        break
                # A cube may already be safely in its slot by the time an occluding arm retracts.
                # Require the cube's identity, support height and clearance of both hands.
                if (self.pending is None and official_slot(name,pos) and
                        abs(pos[2]-origin[2]) <= .012 and len(self.tcp) == 2 and
                        all(dist(hand,pos) > .09 for hand in self.tcp.values())):
                    self.begin_candidate(name, step, "visible_detached")
                    self.last_seen = (step,tuple(pos))
        if self.pending is None:
            return False
        name = self.pending[0]
        item = blocks.get(name, {})
        pos = item.get("world_xyz") if item.get("visible") else None
        supported = (pos is not None and name in self.initial_z and
                     abs(pos[2]-self.initial_z[name]) <= .018)
        return self.observe_placement(step, name, pos, supported, official_slot(name, pos))

    def guidance(self, object_name, has_points):
        self.marked = bool(has_points and object_name == self.active)
