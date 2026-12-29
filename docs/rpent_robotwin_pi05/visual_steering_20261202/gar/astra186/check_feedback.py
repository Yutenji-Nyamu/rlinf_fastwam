"""Verify native feedback offline. Uses the published 24 turns. No network or robot."""
from pathlib import Path
from copy import deepcopy
import json
import math
from rpent_feedback import Feedback, depth_summary, prompt_history, planner_history

HERE = Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE/name).read_bytes())


def run():
    record = load("drawer0-final.json")
    measured = load("drawer0-measured.json")
    xyz = {r["turn"]: r["poses"] for r in measured["rows"]}
    xyz[11] = measured["replayed_120"]
    before = deepcopy(record)
    helper, trace, signals = Feedback(), [], {}
    errors = {}
    byte_sizes = [0, 0]
    total_points = 0
    for r in record["rows"]:
        n, call, receipt = r["turn"], r["call"], r["receipt"]
        obs = dict(kind="observation", poses=xyz.get(n, {}), receipt=receipt)
        if n == len(record["rows"]):
            obs.update(kind="done", native_success=record["outcome"], reason=record["reason"])
        s = helper.observe(call, obs)
        signals[n] = s
        # Only data that would have been available after this particular call.
        trace.append(dict(decision=dict(progress=r["progress"], call=call), receipt=receipt, poses=obs["poses"]))
        if s["signal"] == "motion":
            errors[n] = receipt["data"]["final_dist_m"]*1000
            assert abs(math.dist(call["args"]["xyz"], xyz[n][s["arm"]+"_eef_pose"])*1000-errors[n]) < .001
            assert abs(math.hypot(*s["target_minus_actual_mm"])-errors[n]) < .01
        if s["signal"] == "depth":
            assert s["missing"] == 0
            assert s["row_col_to_xyz_m"] == [[v["pixel"], v["xyz"]] for v in receipt["data"]["samples"]]
            total_points += len(s["row_col_to_xyz_m"])
        if obs["kind"] != "done":
            old = [{**a["decision"],"result":a["receipt"]["data"]} for a in trace[-14:]]
            new = prompt_history(trace)
            assert [x["call"] for x in old] == [x["call"] for x in new]
            context = Feedback.context(obs, trace)
            if context:
                assert json.loads(context.partition(": ")[2]) == s
            byte_sizes[0] += len(json.dumps(old).encode())
            suffix = planner_history(obs, trace)
            assert suffix == json.dumps(new)+context
            byte_sizes[1] += len(suffix.encode())
            # Old records do not include past poses. There must still be an actionable hint.
            legacy = [{k:r[k] for k in ("decision","receipt")} for r in trace]
            if "check" in s:
                assert s["check"] in planner_history(obs, legacy)
    assert record == before
    assert len(trace) == 24 and len(errors) == 13
    assert [n for n,s in signals.items() if s["signal"] == "plan_failed"] == [2,3,4,19]
    assert [n for n,s in signals.items() if s["signal"] == "motion" and "hint" in s] == [21,22]
    assert [n for n,s in signals.items() if s["signal"] == "closed_command"] == [11,16]
    assert [n for n,s in signals.items() if "check" in s] == [12,17]
    assert [n for n,s in signals.items() if s["signal"] == "native_success"] == [24]
    assert signals[24] == {"signal":"native_success"} and not receipt["data"]["completed"]
    assert not any("call" in s for s in signals.values())
    assert total_points == 29
    # Separate robustness checks. These are not extra observations or live robot tests.
    bad = dict(view="head",pixel_order="row_col",coordinate_order="xyz",
               samples=[dict(valid=True,pixel=[1,2],valid_points=1,xyz=[1,2,float('nan')])])
    assert depth_summary(dict(view="head",pixels=[[1,2]]),bad)["missing"] == 1
    bad["samples"][0]["xyz"] = [0,1,2]
    assert depth_summary(dict(view="left_wrist",pixels=[[1,2]]),bad)["missing"] == 1
    stopped = helper.observe(dict(tool="release",args={"arm":"left"}),
                             dict(kind="done",native_success=False,reason="limit"))
    assert stopped["signal"]=="ended" and stopped["native_success"] is False
    assert helper.observe(call, {**obs, "native_success":False})["signal"] == "ended"
    # No prior answer is counted twice. The terminal observation has no next request.
    return dict(turns=len(trace),depth_points=total_points,
        move_residuals_above_mm={limit:[n for n,a in errors.items() if a>limit] for limit in (10,15,20,30,40)},
        original_history_bytes=byte_sizes[0],compact_history_and_hint_bytes=byte_sizes[1],
        bytes_saved_pct=round(100*(1-byte_sizes[1]/byte_sizes[0]),2),
        useful_examples={k:signals[k] for k in (2,3,9,11,12,17,19,21,22,23,24)})


if __name__ == "__main__":
    print(json.dumps(run(),indent=2))
