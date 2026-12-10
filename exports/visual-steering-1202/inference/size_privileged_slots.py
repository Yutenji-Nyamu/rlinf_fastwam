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

class ReversiblePlacementSlots(PrivilegedSlots):
    """Revoke a displaced block independently of when the robot can switch prompts."""
    def __init__(self, initial):
        super().__init__(initial)
        self.selected = self.order[0]
        self.outside_since = {}
        self.revoked = set()
        self.return_seen = {}
        self.ready_to_revisit = None
        self.events = []

    @property
    def active(self):
        return self.selected

    def _still_placed(self, name, xyz, margin):
        i = INDEX[name]
        pos = xyz[i]
        if abs(pos[2] - self.initial[i][2]) > .015 + margin:
            return False
        if official_slot(name, pos, margin=margin):
            return True
        # The native goal also accepts a shifted row. Anchor it to a confirmed,
        # supported neighbor in its region and check every completed adjacent pair.
        neighbors = [(n, INDEX[n]) for n in self.done if abs(INDEX[n] - i) == 1]
        if not any(official_slot(n, xyz[j], margin=margin)
                   and abs(xyz[j][2] - self.initial[j][2]) <= .015 + margin for n, j in neighbors):
            return False
        return all(0 < (xyz[j][0] - pos[0]) * (j - i) < .13 and abs(xyz[j][1] - pos[1]) < .03
                   for _, j in neighbors)

    def _recheck_finished(self, step, xyz):
        for name in tuple(self.done):
            if self._still_placed(name, xyz, margin=.005):
                self.outside_since.pop(name, None)
                continue
            start = self.outside_since.setdefault(name, step)
            if step - start >= 4:
                self.done.remove(name)
                self.revoked.add(name)
                del self.outside_since[name]
                self.events.append(dict(step=step, kind="revoked", object=name, outside_since=start))

    def _restore_settled(self, step, xyz, after):
        # A previously completed block can slide back while the robot is busy elsewhere.
        for name in self.order:
            if name not in self.revoked:
                continue
            i = INDEX[name]
            pos = xyz[i]
            if (not self._still_placed(name, xyz, margin=0.)
                    or any(after[a+"_gripper"] <= .8 and dist(after[a+"_tcp_pose"][:3], pos) < .095 for a in ARMS)):
                self.return_seen.pop(name, None)
                continue
            old = self.return_seen.get(name)
            self.return_seen[name] = (step, tuple(pos))
            if old and step == old[0]+1 and dist(old[1], pos) <= .015:
                self.done.append(name)
                self.revoked.remove(name)
                del self.return_seen[name]
                self.events.append(dict(step=step, kind="restored", object=name))

    def update(self, step, xyz, before, after):
        previous = self.selected
        if previous is not None and previous not in self.done and super().update(step, xyz, before, after):
            self.revoked.discard(previous)
            self.return_seen.pop(previous, None)
            self.events.append(dict(step=step, kind="placed", object=previous))
        self._recheck_finished(step, xyz)
        self._restore_settled(step, xyz, after)
        desired = next((name for name in self.order if name not in self.done), None)
        if desired == previous:
            self.ready_to_revisit = None
            return False
        if desired in self.revoked:
            # Keep executing the current transport until the other block can be put down.
            busy = any(after[a+"_gripper"] <= .8 and any(dist(after[a+"_tcp_pose"][:3], p) < .095 for p in xyz) for a in ARMS)
            settling = self.pending is not None and step - self.pending[1] <= 5
            i = INDEX[desired]
            pos = xyz[i]
            outside = not self._still_placed(desired, xyz, margin=0.)
            if busy or settling or not outside:
                self.ready_to_revisit = None
                return False
            last = self.ready_to_revisit
            stable = bool(last and last[0] == desired and last[1] == step-1 and dist(last[2], pos) <= .005)
            count = last[3] + 1 if stable else 1
            self.ready_to_revisit = (desired, step, tuple(pos), count)
            if count < 3:
                return False
        self.ready_to_revisit = None
        self.selected = desired
        self.holding.clear()
        self.pending = self.last_seen = None
        self.events.append(dict(step=step, kind="route", previous=previous, active=desired))
        return True
