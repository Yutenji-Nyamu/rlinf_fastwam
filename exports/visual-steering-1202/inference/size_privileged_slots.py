"""Select a sorting subtask prompt from simulator state. No simulator coordinates enter the policy."""
from math import dist
from size_slot_routes import SortingSlots, official_slot, release_edge

INDEX = {"small": 2, "middle": 1, "large": 0}
ARMS = ("left", "right")

class PrivilegedSlots(SortingSlots):
    def __init__(self, initial):
        super().__init__()
        self.initial = initial.copy()
        self.holding = set()

    def update(self, step, xyz, before, after):
        name = self.active
        if name is None:
            return False
        i = INDEX[name]
        pos = xyz[i]
        supported = abs(pos[2] - self.initial[i][2]) <= .015
        target = official_slot(name, pos)
        for arm in ARMS:
            key = arm + "_gripper"
            near = dist(after[arm + "_tcp_pose"][:3], pos) < .095
            if after[key] <= .5 and near and pos[2] > self.initial[i][2] + .012:
                self.holding.add(arm)
                self.pending = self.last_seen = None
            if release_edge(before[key], after[key]):
                if arm in self.holding and near:
                    self.released(name, step)
                self.holding.discard(arm)
        if self.pending is None and supported and target and dist(pos,self.initial[i]) > .045:
            if all(dist(after[a+"_tcp_pose"][:3],pos) > .09 for a in ARMS):
                self.begin_candidate(name, step, "placed_and_clear")
        if self.pending and self.observe_placement(step, name, pos, supported, target):
            self.holding.clear()
            return True
        return False
