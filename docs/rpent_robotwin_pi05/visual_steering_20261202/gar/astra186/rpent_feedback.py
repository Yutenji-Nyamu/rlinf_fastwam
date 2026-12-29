"""Postprocess an existing native RPent receipt. No planner, physics calls or edits."""
from math import dist, isfinite

HANDS = ("left", "right")
VIEWS = ("head", "left_wrist", "right_wrist")


def _xyz(v):
    if v is not None and len(v) >= 3 and all(isfinite(x) for x in v[:3]):
        return v[:3]


def _mm(a, b):
    """Signed vector a - b, rounded for the prompt only."""
    return [round(1000 * (i-j), 2) for i, j in zip(a, b)]


def depth_summary(args, data):
    """Keep only valid, matching, same-view row/column -> world metre pairs."""
    view, pixels = args["view"], args["pixels"]
    pairs = {}
    if (view in VIEWS and data.get("view") == view and data.get("pixel_order") == "row_col"
            and data.get("coordinate_order") == "xyz"):
        for s in data.get("samples", ()):
            if (s.get("valid") and s.get("valid_points", 0) > 0
                    and _xyz(s.get("xyz")) is not None):
                pairs[tuple(s["pixel"])] = s["xyz"]
    # Never replace a missing depth by zero, borrow another view or query again here.
    rows = [[p, pairs[tuple(p)]] for p in pixels if tuple(p) in pairs]
    return dict(view=view, row_col_to_xyz_m=rows, missing=len(pixels)-len(rows))


class Feedback:
    """One instance per scene. Call once after a native result, before the next prompt."""
    def __init__(self):
        self.pending = {}
        self.missed_arm = None
        self.failed_arm = None

    def observe(self, call, event):
        """event = {receipt:{data:...}, poses:..., [native_success], [reason], [kind]}."""
        name, a = call["tool"], call["args"]
        d = (event.get("receipt") or {}).get("data", {})
        why = d.get("stop_reason")
        arm = a.get("arm")
        poses = event.get("poses") or {}
        success = event.get("native_success")
        if success is None:
            success = d.get("episode_status", {}).get("eval_success")
        if success is True or (success is None and why == "native_success"):
            return dict(signal="native_success")
        if event.get("kind") == "done" or name == "finish":
            return dict(signal="ended", reason=event.get("reason", why), native_success=success)
        if name == "sample_world_xyz":
            return dict(signal="depth", **depth_summary(a, d))
        if arm not in HANDS:
            return dict(signal="observe")
        if why == "plan_failed" or (d.get("plan_status") not in (None, "Success")
                                    and d.get("executed_steps") == 0):
            repeated = self.failed_arm == arm
            self.failed_arm = arm
            self.missed_arm = None
            return dict(signal="plan_failed", arm=arm, executed=d.get("executed_steps"),
                        hint=("Repeated failure. Consider a nearby intermediate pose."
                              if repeated else "Check reach or collision. Consider changing approach or wrist."))
        if not d.get("executed_steps"):
            return dict(signal="observe", reason=why)
        self.failed_arm = None
        tcp = _xyz(poses.get(arm+"_tcp_pose"))
        if name in ("release", "set_gripper"):
            self.missed_arm = None
            self.pending.pop(arm, None)
            if name == "set_gripper" and a["val"] == 0:
                self.pending[arm] = tcp
                return dict(signal="closed_command", arm=arm, opening=d.get("gripper_val"),
                            hint="Closure alone cannot confirm a grasp. Check object motion on the next move.")
            return dict(signal="jaw", arm=arm, opening=d.get("gripper_val"))
        out = dict(signal="motion", arm=arm)
        ee = _xyz(poses.get(arm+"_eef_pose"))
        goal = _xyz(a.get("xyz"))
        residual = d.get("final_dist_m")
        if goal is not None and ee is not None:
            out["target_minus_actual_mm"] = _mm(goal, ee)
            if residual is None:
                residual = dist(goal, ee)
        if residual is not None:
            out["error_mm"] = round(1000*residual, 2)
            if residual > .020:
                out["hint"] = ("Persistent wrist offset. Consider another approach angle."
                               if self.missed_arm == arm else
                               "Check measured wrist and fingertip positions before continuing.")
                self.missed_arm = arm
            else:
                self.missed_arm = None
        if name == "move_to" and arm in self.pending:
            start = self.pending[arm]
            if start is None or tcp is None or dist(start, tcp) > .001:
                self.pending.pop(arm)
                if start is not None and tcp is not None:
                    out["tcp_motion_mm"] = _mm(tcp, start)
                out["check"] = "From current views, did the object move with this hand?"
        return out

    @staticmethod
    def context(observation, trace):
        """Adapter for existing planner(observation, trace), including a restored prefix."""
        import json
        if not trace:
            return ""
        # Reconstruct state only from already received tool results. The current
        # pose is never substituted for a previous state.
        memo = Feedback()
        for r in trace[:-1]:
            memo.observe(r["decision"]["call"], {"receipt": r["receipt"], "poses": r.get("poses") or {}})
        r = trace[-1]
        info = memo.observe(r["decision"]["call"], {**observation, "receipt": r["receipt"]})
        if info["signal"] in ("depth", "jaw", "observe"):
            return ""
        return "\nMeasured RPent feedback: " + json.dumps(info, separators=(",", ":"))


def prompt_history(trace):
    """Compress only depth wrappers, retaining every valid point at its original precision."""
    output = []
    for r in trace[-14:]:
        call = r["decision"]["call"]
        data = r["receipt"]["data"]
        if call["tool"] == "sample_world_xyz":
            data = depth_summary(call["args"], data)
        output.append({**r["decision"], "result": data})
    return output


def planner_history(observation, trace):
    """Drop-in suffix for the native planner's 'Earlier actions and outcomes' text."""
    import json
    return json.dumps(prompt_history(trace), allow_nan=False) + Feedback.context(observation, trace)
