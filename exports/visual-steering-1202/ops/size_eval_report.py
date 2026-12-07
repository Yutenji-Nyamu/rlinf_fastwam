"""Paired native results and attribution from independently saved simulator measurements."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"inference"))
from size_stage_monitor import ARMS, NAMES, SizeStageMonitor, pairs_in_order


def read(path):
    return json.loads(path.read_bytes())


def pixel(camera, xyz):
    view = np.asarray(camera["extrinsic_cv"])[:3] @ np.r_[xyz, 1.]
    uvz = np.asarray(camera["intrinsic_K"]) @ view
    return uvz[:2]/uvz[2] if uvz[2]>0 else None


def native_observation(initial, trace, t):
    if not t:
        return (np.asarray(initial["xyz"]), {a:initial.get("tcp",{}).get(a) for a in ARMS},
                dict(left=initial["initial_qpos"][6],right=initial["initial_qpos"][13]))
    row = trace[t-1]
    if row[0]!=t:
        raise ValueError(f"Misaligned scorer row at {t}")
    return row[1:10].reshape(3,3), dict(left=row[10:13],right=row[13:16]), dict(left=row[16],right=row[17])


def failure_breakdown(root, seeds):
    """Describe native failures using measured block motion and the published terminal predicates."""
    from size_dev_recovery import trace_entry
    patterns, alarms, unmet = Counter(), Counter(), Counter()
    details, successful_alerts = [], []
    for seed in seeds:
        scene = root / f"seed-{seed}"
        result = read(scene / "result.json")
        if result["native_success"] and root.name != "A":
            continue
        initial = read(scene / "initial.json")
        with np.load(scene / "scorer.npz", allow_pickle=False) as receipt:
            trace = receipt["step_xyz_tcp_grip_qpos"]
        first = trace_entry(trace, initial)
        if result["native_success"]:
            if first:
                successful_alerts.append(dict(seed=seed, reason=first["reason"], step=first["observed_step"],
                                              native_success_step=result["steps"]))
            continue
        xyz = trace[:, 1:10].reshape(-1, 3, 3)
        change = xyz[:, :, 2].max(axis=0) - np.asarray(initial["xyz"])[:, 2]
        lifted = [name for name, dz in zip(NAMES, change) if dz > .025]
        final = dict(zip(NAMES, xyz[-1]))
        dx, dy = np.diff(xyz[-1], axis=0)[:, :2].T
        opened = all(trace[-1, 16:18] > .8)
        failed = []
        if any(dx <= 0):
            failed.append("wrong_order")
        if any(abs(dx) >= .13):
            failed.append("horizontal_spacing")
        if any(abs(dy) >= .03):
            failed.append("row_alignment")
        if not opened:
            failed.append("grippers_not_both_open")
        unmet.update(failed)
        if len(lifted) < 3:
            pattern = f"lifted_{len(lifted)}_of_3"
        elif "wrong_order" in failed:
            pattern = "all_lifted_wrong_order"
        elif not all(pairs_in_order(final)):
            pattern = "all_lifted_spacing_or_alignment"
        elif not opened:
            pattern = "all_lifted_row_correct_grippers"
        else:
            pattern = "native_failure_other"
        reason = first["reason"] if first else "no_earlier_oracle_alarm"
        patterns[pattern] += 1
        alarms[reason] += 1
        details.append(dict(seed=seed, steps=result["steps"], lifted=lifted, pattern=pattern,
                            unmet_terminal=failed, first_oracle_alarm=reason,
                            alarm_step=first["observed_step"] if first else None))
    report = dict(n=len(seeds), success=len(seeds)-len(details), failures=len(details),
                by_trace_pattern=dict(patterns), unmet_terminal_may_overlap=dict(unmet),
                first_oracle_alarm=dict(alarms), cases=details)
    if root.name == "A":
        report["unassisted_successes_with_oracle_alert"] = successful_alerts
    return report


def diagnose(scene):
    initial, result = read(scene/"initial.json"), read(scene/"result.json")
    trace = np.load(scene/"scorer.npz")["step_xyz_tcp_grip_qpos"]
    observer = SizeStageMonitor()
    camera = initial["camera"]
    events, oracle, visible_at = [], [], {}
    for s in (scene/"monitor.jsonl").read_text().splitlines():
        e = json.loads(s)
        t = e["step"]
        xyz, tcp, grip = native_observation(initial,trace,t)
        true_blocks = {n:dict(world_xyz=p.tolist(), uv=pixel(camera,p)) for n,p in zip(NAMES,xyz)}
        o = observer.observe(t,true_blocks,grip,tcp,e.get("command"),
                             terminal=t==result["steps"],closures=e.get("closures",[]))
        if o["trigger"]:
            oracle.append([t,o["reason"]])
        if e["monitor"]["trigger"]:
            events.append([t,e["monitor"]["reason"]])
            visible_at[t] = e["blocks"]
    actions = read(scene/"interventions.json") if (scene/"interventions.json").exists() else []
    corrections = []
    for i, action in enumerate(actions):
        if not action["delivered"]:
            continue
        t = action["step"]
        end = actions[i+1]["step"] if i+1<len(actions) else len(trace)
        xyz,initial_tcp,initial_grip = native_observation(initial,trace,t)
        arm, obj = action["direct"]["arm"], action["direct"]["object"]
        source = next((p["uv"] for p in action["delivered"]["event_points"] if p["kind"]=="source"),None)
        centres = [pixel(camera,p) for p in xyz]
        distances = {n:round(float(np.linalg.norm(p-source)),1) for n,p in zip(NAMES,centres)
                     if p is not None and source is not None}
        contour = (visible_at.get(t, {}).get(obj) or {}).get("contour_uv")
        in_mask = None
        if source is not None and contour and len(contour) >= 3:
            import cv2
            # Use the monitor's independently saved mask of the named block,
            # including for direct points and for agent boxes centred elsewhere.
            in_mask = cv2.pointPolygonTest(np.asarray(contour, np.float32), tuple(map(float,source)), False) >= 0
        # A nearest centre is a geometric diagnostic. RGB preserves occlusion and object boundaries for review.
        actual = None
        arm_slice, index = (slice(10,13),16) if arm=="left" else (slice(13,16),17)
        k = NAMES.index(obj)
        already_held = (initial_grip[arm] <= .5 and xyz[k,2]-initial["xyz"][k][2] > .025
                        and np.linalg.norm(xyz[k]-initial_tcp[arm]) < .075)
        segment = trace[t:end]
        distance_to_target = np.linalg.norm(segment[:,1+3*k:4+3*k]-segment[:,arm_slice], axis=1)
        near = distance_to_target < .075
        for row in trace[t:end]:
            current = row[1:10].reshape(3,3)
            distances3 = np.linalg.norm(current-row[arm_slice],axis=1)
            held = [n for n in range(3) if row[index]<=.5 and current[n,2]-xyz[n,2]>.025 and distances3[n]<.075]
            if len(held)==1:
                actual = NAMES[held[0]]
                break
        corrections.append(dict(step=t, arm=arm, commanded=obj, source_uv=source, centre_distances_px=distances,
                                inside_named_sam_mask=in_mask,
                                available_actions=len(segment),target_already_raised_at_closed_hand=bool(already_held),
                                approached_within_75mm=bool(np.any(near)),
                                closed_within_75mm=bool(np.any(near & (segment[:,index]<=.5))),
                                observed_lift=actual, point_method=action.get("point_method_used"),
                                direct_uv=action["direct"].get("grasp_uv"), box_xyxy=action["direct"].get("box_xyxy"),
                                sam_uv=((action.get("refined") or {}).get("point") or {}).get("uv")))
    # Match each alarm to at most one same-cause oracle alarm. Report unmatched alarm windows explicitly.
    remaining = oracle.copy()
    matched = 0
    for step,reason in events:
        eligible = [v for v in remaining if v[1]==reason and abs(v[0]-step)<=75]
        if eligible:
            remaining.remove(min(eligible,key=lambda v:abs(v[0]-step)))
            matched+=1
    return dict(seed=result["seed"], visual_alarms=events, privileged_alarms=oracle, matched_within_75_steps=matched,
                unmatched_visual=len(events)-matched, unmatched_privileged=len(remaining), corrections=corrections)


def paired(formal, seeds):
    counts, totals = Counter(), Counter()
    by_intervention = {"with_correction": Counter(), "zero_corrections": Counter()}
    rows = []
    for seed in seeds:
        a, b = [formal/c/f"seed-{seed}" for c in ("A","B")]
        ai,bi = read(a/"initial.json"),read(b/"initial.json")
        for k in ("goal","checkpoint","seed","horizon","limit","denoising_steps"):
            if ai[k]!=bi[k]:
                raise ValueError(f"Unpaired {k} for seed {seed}")
        for k in ("initial_qpos","xyz"):
            if not np.allclose(ai[k],bi[k],atol=1e-6,rtol=0):
                raise ValueError(f"Initial {k} differs for seed {seed}")
        for k in ("intrinsic_K","extrinsic_cv"):
            if not np.allclose(ai["camera"][k],bi["camera"][k],atol=1e-6,rtol=0):
                raise ValueError(f"Camera {k} differs for seed {seed}")
        with Image.open(a/"initial.png") as im_a, Image.open(b/"initial.png") as im_b:
            rgb_mae = float(np.abs(np.asarray(im_a,dtype=np.int16)-np.asarray(im_b,dtype=np.int16)).mean())
        ar,br = read(a/"result.json"),read(b/"result.json")
        if (ar["condition"], br["condition"]) != ("A", "B") or any(r["seed"] != seed for r in (ar, br)):
            raise ValueError(f"Results do not identify A/B and seed {seed}")
        outcome = {(True,True):"both",(False,False):"neither",(True,False):"A_only",(False,True):"B_only"}[
            ar["native_success"],br["native_success"]]
        counts[outcome]+=1
        by_intervention["with_correction" if br["interventions"] else "zero_corrections"][outcome] += 1
        row = diagnose(b)
        for k in ("matched_within_75_steps","unmatched_visual","unmatched_privileged"):
            totals[k]+=row[k]
        initial_request = None
        if outcome in ("A_only", "B_only"):
            # A paired outcome difference can occur with no agent correction. Retain
            # the actual inputs, sampled noise identity and first policy outputs.
            chunks = []
            for path in (a,b):
                with (path / "chunks.jsonl").open() as stream:
                    chunks.append(json.loads(next(stream)))
            with np.load(a/"input-0000.npz") as act_a, np.load(b/"input-0000.npz") as act_b:
                initial_request = dict(same_noise=chunks[0]["noise_seed"] == chunks[1]["noise_seed"],
                                       same_instruction=chunks[0]["instruction"] == chunks[1]["instruction"],
                                       head_input_exact=bool(np.array_equal(act_a["model_head"], act_b["model_head"])),
                                       wrists_exact=bool(np.array_equal(act_a["wrists"], act_b["wrists"])),
                                       state_exact=bool(np.array_equal(act_a["state"], act_b["state"])),
                                       max_abs_first_action_chunk=float(np.max(np.abs(act_a["actions"]-act_b["actions"]))))
        rows.append(dict(outcome=outcome,initial_head_rgb_mae=rgb_mae,first_request=initial_request,A=ar,B=br,diagnosis=row))
    grasp_commands=[command for row in rows for command in row["diagnosis"]["corrections"] if command["source_uv"]]
    observed = Counter()
    by_mask = {k:Counter() for k in ("inside", "outside", "unavailable")}
    clear = Counter()
    for command in grasp_commands:
        lift = ("target_lift" if command["observed_lift"] == command["commanded"] else
                "other_lift" if command["observed_lift"] is not None else "no_observed_lift")
        observed[lift] += 1
        by_mask[{True:"inside",False:"outside",None:"unavailable"}[command["inside_named_sam_mask"]]][lift] += 1
        if command["inside_named_sam_mask"] and not command["target_already_raised_at_closed_hand"] and command["available_actions"]>=50:
            clear["n"] += 1
            clear[lift] += 1
            if lift == "no_observed_lift":
                if not command["approached_within_75mm"]:
                    clear["no_lift_never_near"] += 1
                elif not command["closed_within_75mm"]:
                    clear["no_lift_near_without_closing"] += 1
                else:
                    clear["no_lift_closed_near"] += 1
    return dict(n=len(rows), native_success={"A":counts["both"]+counts["A_only"], "B":counts["both"]+counts["B_only"]},
                paired_counts={k:counts[k] for k in ("both","A_only","B_only","neither")},
                paired_by_actual_correction={group:{k:values[k] for k in ("both","A_only","B_only","neither")}
                                             for group,values in by_intervention.items()},
                difference=(counts["B_only"]-counts["A_only"])/len(rows), alarms=dict(totals),
                failures={c:failure_breakdown(formal/c,seeds) for c in ("A","B")},
                grasp_commands={"total":len(grasp_commands),
                                "selected_method":dict(Counter(c["point_method"] or "unrecorded" for c in grasp_commands)),
                                "by_named_sam_mask":{k:dict(v) for k,v in by_mask.items()},
                                "inside_mask_not_preheld_at_least_50_actions":dict(clear),
                                "following_lift":{k:observed[k] for k in ("target_lift","other_lift","no_observed_lift")}},
                scenes=rows)


def public_summary(pair):
    result = {k:pair[k] for k in ("n","native_success","paired_counts","paired_by_actual_correction",
                                  "difference","alarms","grasp_commands")}
    result["harness"] = {k:sum(scene["B"].get(k,0) for scene in pair["scenes"])
                         for k in ("callbacks","interventions","agent_unavailable")}
    result["failure_patterns"] = {group:r["by_trace_pattern"] for group,r in pair["failures"].items()}
    autonomous = [s["first_request"] for s in pair["scenes"] if s["outcome"] in ("A_only","B_only")
                  and not s["B"]["interventions"]]
    diffs = [r["max_abs_first_action_chunk"] for r in autonomous]
    result["discordant_without_correction"] = dict(n=len(diffs),
        identical_first_inputs_and_noise=sum(all(r[k] for k in ("same_instruction","head_input_exact","wrists_exact",
                                                                 "state_exact","same_noise")) for r in autonomous),
        first_action_chunk_max_abs_range=[min(diffs),max(diffs)] if diffs else [])
    return result


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("seeds",type=Path)
    a=parser.parse_args()
    result=paired(a.root,read(a.seeds)["seeds"])
    tmp=a.root/"paired.partial"
    tmp.write_text(json.dumps(result,indent=2))
    tmp.replace(a.root/"paired.json")
    tmp=a.root/"paired-summary.partial"
    tmp.write_text(json.dumps(public_summary(result),indent=2))
    tmp.replace(a.root/"paired-summary.json")
    from size_queue_handoff import yield_after_pair
    if yield_after_pair(a.root):
        # The waiting owner resumes from this committed pair, before any new GPU allocation.
        raise SystemExit(75)
