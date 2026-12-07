"""Register this source as a monitor for the initial, single-source size-sorting grasp."""
import numpy as np


def monitor(ctx):
    sources = [p for p in ctx.get("issued_guidance", {}).get("event_points", [])
               if p.get("kind") == "source" and p.get("uv") is not None]
    if len(sources) != 1:
        return False
    source = sources[0]
    key = (source.get("arm"), tuple(source["uv"]))
    if ctx["memory"].get("checked_source") == key:
        return False
    for step in ctx["per_step"]:
        closes = step.get("grasp_closures", [])
        if not closes:
            continue
        # Simultaneous closes cannot be assigned to this single target.
        ctx["memory"]["checked_source"] = key
        if len(closes) != 1:
            return False
        close = closes[0]
        uv, width = close.get("uv"), close.get("head_width")
        if uv is None or not width or not np.all(np.isfinite(uv)):
            return False
        difference = float(np.linalg.norm(np.asarray(uv) - source["uv"]))
        if difference > .09 * width:
            return {"trigger": True, "reason": "first gripper closure far from the source disc",
                    "arm": close["arm"], "distance_px": round(difference, 1)}
        return False
    return False
