"""Causal progress and exception predicates for RoboTwin blocks_ranking_size."""
from itertools import groupby

import numpy as np
from size_grasp_guard import monitor as check_first_close

NAMES = ("large", "middle", "small")
ARMS = ("left", "right")


def pairs_in_order(xyz):
    """The two x/y inequalities from the official check_success, in world metres."""
    pairs = []
    for a, b in zip(NAMES, NAMES[1:]):
        if xyz[a] is None or xyz[b] is None:
            pairs.append(None)
        else:
            dx, dy = (xyz[b] - xyz[a])[:2]
            pairs.append(bool(0 < dx < .13 and abs(dy) < .03))
    return pairs


def oracle_blocks(task):
    """Evaluation-side input only. Match RoboTwin's large=block1 to small=block3."""
    return {name: {"world_xyz": getattr(task, f"block{i}").get_pose().p.tolist(), "visible": True}
            for i, name in enumerate(NAMES, 1)}


def vector(value, size):
    if value is None:
        return None
    arr = np.asarray(value, dtype=float)
    return arr if arr.shape == (size,) and np.isfinite(arr).all() else None


def distance(a, b):
    return float(np.linalg.norm(a - b))


class CommandApproachMonitor:
    """One recall if an active, observed grasp fails to approach its named block."""

    def __init__(self):
        self.command_id = None
        self.last_seen = self.since = None
        self.distance_at_start = None
        self.finished = False

    def observe(self, step, command, blocks, hands):
        if not command or not command.get("source_uv"):
            return None
        if command["id"] != self.command_id:
            self.command_id = command["id"]
            self.last_seen = self.since = None
            self.finished = False
        item = blocks.get(command["object"]) or {}
        hand = vector(hands.get(command["arm"]), 3)
        position = vector(item.get("world_xyz"), 3)
        if self.finished or not item.get("visible") or position is None or hand is None:
            return None
        separation = distance(hand, position)
        if separation <= .075:
            self.finished = True
            return None
        if (self.last_seen is None or step-self.last_seen > 50 or separation < .12
                or separation < self.distance_at_start-.025):
            self.since, self.distance_at_start = step, separation
        self.last_seen = step
        if step-self.since >= 100:
            self.finished = True
            return dict(reason="commanded_hand_not_approaching", arm=command["arm"], object=command["object"],
                        distance_cm=round(separation*100,1), since=self.since)
        return None


class SizeStageMonitor:
    """One instance per episode and per observer. Calling observe never executes an action."""

    def __init__(self, stall_steps=100):
        self.stall_steps = stall_steps
        self.resting = {}
        self.initial = {}
        self.moved = set()
        self.missed = {}
        self.pair_evidence = {}
        self.last_recall = None
        self.last_reason = None
        self.last_command_id = None
        self.grasp_memory = {}
        self.arms = {arm: {} for arm in ARMS}
        self.last_grip = {}
        self.anchor = None
        self.anchor_step = 0
        self.stall_reported = False
        self.last_step = -1

    def _advance_arm(self, arm, step, grip, hand, xyz, blocks, command):
        state = self.arms[arm]
        closed = grip <= .5
        previous = self.last_grip.get(arm, grip)
        self.last_grip[arm] = grip
        if closed and previous > .5:
            state.clear()
            state["start"] = step
            state["command"] = dict(command) if command else {}
            state["origin"] = {k: v.copy() for k, v in self.resting.items()}
        if hand is None:
            return "unknown", None
        if closed:
            close = [(distance(pos, hand), name) for name, pos in xyz.items() if pos is not None]
            close.sort()
            clear = (close and close[0][0] <= .075 and
                     (len(close) == 1 or close[1][0] - close[0][0] > .018))
            if clear and not state.get("held"):
                name = close[0][1]
                origin = state.get("origin", {}).get(name)
                if origin is not None:
                    state["near"] = name
                    # Closed, object moved from rest, and hand is still alongside it.
                    rise = xyz[name][2] - origin[2]
                    if rise > .025 or distance(xyz[name], origin) > .045:
                        state["held"] = name
                        self.moved.add(name)
                        self.missed.pop(name, None)
            held = state.get("held")
            cmd = state.get("command") or {}
            error = None
            if held:
                expected = cmd.get("object")
                if expected in NAMES and (held != expected or cmd.get("arm", arm) != arm):
                    error = "commanded_grasp_mismatch"
                origin = state.get("origin", {}).get(held)
                slipped = (xyz[held] is not None and origin is not None
                           and xyz[held][2] < origin[2] + .018 and distance(xyz[held], hand) > .105)
                state["slip_reads"] = state.get("slip_reads", 0) + 1 if slipped else 0
                if state["slip_reads"] >= 2:
                    error = "dropped_before_release"
                phase = "carry"
            else:
                near = state.get("near")
                origin = state.get("origin", {}).get(near)
                # A closed hand that moved away while the same visible block stayed at rest.
                empty = (near and xyz[near] is not None and origin is not None
                         and distance(xyz[near], origin) < .012 and distance(xyz[near], hand) > .095)
                state["empty_reads"] = state.get("empty_reads", 0) + 1 if empty else 0
                if state["empty_reads"] == 2:
                    self.missed[near] = self.missed.get(near, 0) + 1
                    if cmd.get("object") == near or self.missed[near] >= 2:
                        error = "empty_grasp"
                phase = "grasp"
            return phase, self._once(state, error)
        if previous <= .5 and grip > .5:
            state["released"] = state.pop("held", None)
            state["release_step"] = step
        released = state.get("released")
        if released and xyz[released] is not None:
            if distance(xyz[released], hand) <= .085:
                return "release", None
            previous_pos = state.get("released_pos")
            state["released_pos"] = xyz[released].copy()
            if previous_pos is None or distance(previous_pos, xyz[released]) > .012:
                return "verify_place", None
            cmd = state.get("command") or {}
            target = vector(cmd.get("target_uv"), 2)
            uv = vector((blocks.get(released) or {}).get("uv"), 2)
            name = cmd.get("object")
            mismatch = (released == name and target is not None and uv is not None
                        and cmd.get("arm", arm) == arm and cmd.get("image_width", 0) > 0
                        and distance(uv, target) > .09 * cmd["image_width"])
            state["released"] = None
            self.resting[released] = xyz[released].copy()
            return "placed", self._once(state, "off_commanded_target" if mismatch else None)
        return "approach", None

    @staticmethod
    def _once(state, reason):
        if reason and reason not in state.setdefault("reported", set()):
            state["reported"].add(reason)
            return reason
        return None

    def _stalled(self, step, hands, grip, xyz, pairs):
        if any(hands[a] is None for a in ARMS):
            self.anchor = None
            return False
        still = self.anchor is not None
        if still:
            tcps, g, blocks = self.anchor
            still = (all(distance(hands[a], tcps[a]) < .018 and abs(grip[a] - g[a]) < .12 for a in ARMS)
                     and all(distance(xyz[n], blocks[n]) < .018 for n in NAMES
                             if xyz[n] is not None and blocks[n] is not None))
        if not still:
            self.anchor = (hands.copy(), grip.copy(), xyz.copy())
            self.anchor_step = step
            self.stall_reported = False
        # Proprioception alone detects a physically stationary robot. If all blocks
        # are known and the native row geometry already holds, allow ongoing opening.
        if step - self.anchor_step < self.stall_steps or self.stall_reported or pairs == [True, True]:
            return False
        self.stall_reported = True
        return True

    def _unfinished_row(self, step, xyz, grip, pairs):
        # The small block can rest on another cube. Both open hands and the
        # maximum physical cube height bound this alternative support surface.
        open_hands = all(g > .8 for g in grip.values())
        def supported(n):
            height = xyz[n][2] - self.initial[n][2]
            return -.030 < height < (.070 if open_hands else .030)

        for n in self.initial:
            if (xyz[n] is not None and supported(n)
                    and distance(self.initial[n][:2], xyz[n][:2]) > .050):
                self.moved.add(n)
        if len(self.moved) < 2 or not open_hands or pairs == [True, True]:
            self.pair_evidence.clear()
            return False
        # Official success is the conjunction of two neighbour relations.
        # An actually observed invalid pair is sufficient even with a hidden third cube.
        for a, b in (("large", "middle"), ("middle", "small"), ("large", "small")):
            if xyz[a] is None or xyz[b] is None or a not in self.initial or b not in self.initial:
                continue
            pos = np.stack([xyz[a], xyz[b]])
            dx, dy = (pos[1] - pos[0])[:2]
            wrong = dx < -.015 or dx > .145 or abs(dy) > .045
            # Two already placed neighbours can be inverted even before the
            # remaining block reappears. Spacing alone is provisional until all
            # three have been moved.
            if len(self.moved) < 3 or (a, b) == ("large", "small"):
                wrong = a in self.moved and b in self.moved and dx < -.025
            pair = (a, b)
            if not (wrong and supported(a) and supported(b)):
                self.pair_evidence.pop(pair, None)
                continue
            old = self.pair_evidence.get(pair)
            if (old is None or step - old[1] > 75
                    or np.max(np.linalg.norm(pos - old[2], axis=1)) > .025):
                self.pair_evidence[pair] = (step, step, pos, False)
            else:
                since, _, anchor, fired = old
                self.pair_evidence[pair] = (since, step, anchor, fired or step-since >= 50)
                if not fired and step-since >= 50:
                    return True
        return False

    def observe(self, step, blocks, grippers, tcp, command=None, terminal=False, closures=()):
        if step <= self.last_step:
            raise ValueError("Each observer needs strictly increasing episode action indices")
        self.last_step = step
        xyz = {n: vector((blocks.get(n) or {}).get("world_xyz"), 3)
               if (blocks.get(n) or {}).get("visible", True) else None for n in NAMES}
        hands = {a: vector(tcp.get(a), 3) for a in ARMS}
        grip = {a: float(grippers[a]) for a in ARMS}
        cmd_id = command.get("id") if command else None
        if cmd_id is not None and cmd_id != self.last_command_id:
            # Issuing a correction does not move a cube. Preserve the observed
            # wrong row and allow the policy time to perform the correction.
            self.anchor = None
            self.stall_reported = False
            self.last_command_id = cmd_id
            self.grasp_memory = {}
            for arm in ARMS:
                self.arms[arm]["command"] = {}
            if command.get("source_uv") is None and command.get("arm") in ARMS:
                self.arms[command["arm"]]["command"] = dict(command)
        if not self.last_grip:
            self.resting = {n: v.copy() for n, v in xyz.items() if v is not None}
            self.initial = self.resting.copy()
        pairs = pairs_in_order(xyz)
        complete = pairs == [True, True] and all(g > .8 for g in grip.values())
        stages, reasons = {}, []
        source = vector((command or {}).get("source_uv"), 2)
        if source is not None and len(closures):
            issued = {"event_points": [{"arm": command["arm"], "kind":"source", "uv":source.tolist()}]}
            per_step = [{"grasp_closures": list(events)}
                        for _, events in groupby(closures, key=lambda e: e.get("step"))]
            closure_result = check_first_close({"memory":self.grasp_memory, "issued_guidance":issued,
                                                 "per_step": per_step})
            if closure_result:
                reasons.append(("closure_far_from_commanded_point", closure_result["arm"]))
        for arm in ARMS:
            stages[arm], error = self._advance_arm(arm, step, grip[arm], hands[arm], xyz, blocks, command)
            if error:
                reasons.append((error, arm))
        if self._unfinished_row(step, xyz, grip, pairs):
            reasons.append(("settled_neighbor_order_wrong", None))
        if self._stalled(step, hands, grip, xyz, pairs):
            reasons.append(("sustained_stall", None))
        phase = next((s for s in ("carry", "verify_place", "release", "placed", "grasp") if s in stages.values()),
                     "approach" if "approach" in stages.values() else "unknown")
        reason, arm = reasons[0] if reasons and not (terminal or complete) else ("", None)
        # Occlusion or a wandering open hand can toggle both low-level predicates
        # repeatedly while the blocks occupy the very same wrong row. Re-arm only
        # after an observed block has moved, or after a newly issued intervention.
        if reason in ("sustained_stall", "settled_neighbor_order_wrong") and self.last_reason == reason and self.last_recall:
            known = [n for n in NAMES if self.last_recall[n] is not None and xyz[n] is not None]
            if known and all(distance(self.last_recall[n], xyz[n]) < .04 for n in known):
                reason, arm = "", None
        if reason:
            self.last_recall = xyz.copy()
            self.last_reason = reason
        return dict(step=int(step), stage="row_complete" if complete else phase, arms=stages,
                    pairs=pairs, complete=complete, trigger=bool(reason), reason=reason,
                    arm=arm, visible=[n for n in NAMES if xyz[n] is not None],
                    evidence=dict(held={a: self.arms[a].get("held") for a in ARMS},
                                  stationary_steps=int(step - self.anchor_step)))
