"""Audit paired rollouts at the first intervention using the saved policy inputs and native trajectory."""
import argparse
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image

from size_example_page import figure


NAMES = ("large", "middle", "small")
OBJECT = dict(zip(NAMES, ("大块", "中块", "小块")))
ARM = {"left": "左手", "right": "右手"}
REASON = {"settled_neighbor_order_wrong": "放稳后的相邻块排列有误",
          "sustained_stall": "持续停滞", "empty_grasp": "抓空",
          "commanded_grasp_mismatch": "抓取与指令不符"}
FAILED = {"wrong_order": "大小顺序", "horizontal_spacing": "左右间距",
          "row_alignment": "前后对齐", "grippers_not_both_open": "双手张开"}


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(x) for x in path.read_bytes().splitlines()]


def trace(scene):
    with np.load(scene/"scorer.npz", allow_pickle=False) as file:
        return file["step_xyz_tcp_grip_qpos"]


def first_separation(a, b, stop, metres):
    """First of ten consecutive post-action states, equally indexed in A and B."""
    pos_a = a[:stop, 1:10].reshape(-1, 3, 3)
    pos_b = b[:stop, 1:10].reshape(-1, 3, 3)
    distance = np.linalg.norm(pos_a - pos_b, axis=2)
    found = []
    for column, name in enumerate(NAMES):
        spans = np.convolve((distance[:, column] > metres).astype(int), np.ones(10, int), "valid")
        starts = np.flatnonzero(spans == 10)
        if len(starts):
            found.append((int(starts[0]) + 1, name))
    return min(found) if found else None


def active_source(chunks, correction, rows):
    """Count only actions sampled with this specific source point in the actual model input."""
    t = correction["step"]
    arm = correction["arm"]
    action_inputs = [chunk for chunk in chunks if (chunk["guidance"] or {}).get("frame_id") == t]
    source_inputs = [c for c in action_inputs if any(
        p["kind"] == "source" and p["arm"] == arm for p in c["guidance"]["event_points"])]
    duration = sum(c["end"] - c["start"] for c in source_inputs)
    i = NAMES.index(correction["commanded"])
    hand = slice(10, 13) if arm == "left" else slice(13, 16)
    min_cm = None
    for c in source_inputs:
        segment = rows[c["start"]:c["end"]]
        cm = float(100*np.min(np.linalg.norm(segment[:, 1+3*i:4+3*i]-segment[:, hand], axis=1)))
        min_cm = cm if min_cm is None else min(cm, min_cm)
    return dict(source_actions=duration, cue_actions=sum(c["end"]-c["start"] for c in action_inputs),
                closest_cm_on_source=None if min_cm is None else round(min_cm, 1))


def review(formal):
    from size_eval_report import native_observation, pixel
    from size_named_source import named_source
    from size_stage_monitor import CommandApproachMonitor
    pair = read(formal/"paired.json")
    fails = {r["seed"]: r for r in pair["failures"]["B"]["cases"]}
    a_alarms = {r["seed"]: r for r in pair["failures"]["A"]["unassisted_successes_with_oracle_alert"]}
    first_batches = {}
    for condition in ("A", "B"):
        batches = {}
        for f in sorted((formal/condition).glob("batches-*.jsonl")):
            for batch in lines(f):
                for req in batch["requests"]:
                    if req["call"] == 1:
                        batches.setdefault(req["seed"], set()).add(batch["batch_size"])
        first_batches[condition] = batches
    cases, exposures = [], []
    for scene in pair["scenes"]:
        seed = scene["B"]["seed"]
        a, b = (formal / condition / f"seed-{seed}" for condition in ("A", "B"))
        corrections = scene["diagnosis"]["corrections"]
        if not corrections and scene["outcome"] != "A_only":
            continue
        br = trace(b)
        chunks = lines(b/"chunks.jsonl")
        views = {obs["step"]: obs for obs in lines(b/"monitor.jsonl")}
        initial = read(b/"initial.json")
        cue_info = []
        for c in corrections:
            cue = dict(c, **active_source(chunks, c, br))
            if cue["source_uv"] is not None:
                t, name = c["step"], c["commanded"]
                proposed, decision = named_source(c["source_uv"], views[t]["blocks"].get(name))
                xyz, _, _ = native_observation(initial, br, t)
                target = pixel(initial["camera"], xyz[NAMES.index(name)])
                cue["named_source_test"] = {"decision": decision, "point": proposed,
                                            "target_distance_px": round(float(np.linalg.norm(target-proposed)),1)
                                            if target is not None else None}
                checker=CommandApproachMonitor()
                end=t+c["available_actions"]
                q=24 if c["arm"]=="left" else 31
                closed=np.flatnonzero((br[t-1:end-1,q]>.5)&(br[t:end,q]<=.5))
                source_end=t+int(closed[0])+1 if len(closed) else end+1
                cue["approach_alert"]=None
                for step, obs in views.items():
                    if not t<step<=end or step>=source_end or step==len(br) or obs["monitor"]["complete"]:
                        continue
                    cmd=obs["command"]
                    if not cmd or cmd.get("id")!=t:
                        continue
                    _,hands,_=native_observation(initial,br,step)
                    alert=checker.observe(step,cmd,obs["blocks"],hands)
                    if alert and not obs["monitor"]["trigger"]:
                        cue["approach_alert"]=dict(step=step,**alert)
                        break
            cue_info.append(cue)
            if cue["source_uv"] is not None:
                exposures.append(dict(seed=seed, **cue))
        if scene["outcome"] != "A_only":
            continue
        ar = trace(a)
        first = corrections[0]["step"] if corrections else None
        stop = min(len(ar), len(br), first if first is not None else len(br))
        with np.load(a/"input-0000.npz") as u, np.load(b/"input-0000.npz") as v:
            input_checks = {k: bool(np.array_equal(u[k], v[k])) for k in ("model_head", "wrists", "state")}
            delta = float(np.max(np.abs(u["actions"]-v["actions"])))
        diagnostics = scene["diagnosis"]
        visible = diagnostics["visual_alarms"]
        truth = diagnostics["privileged_alarms"]
        first_truth_view=None
        if truth:
            view=views[truth[0][0]]
            first_truth_view=dict(identified=[k for k,v in view["blocks"].items() if v.get("world_xyz") is not None],
                                  visual_pairs=view["monitor"]["pairs"], visual_trigger=view["monitor"]["trigger"])
        event = next((r for r in visible if r[0] == first), None)
        agreement = bool(event and any(reason == event[1] and abs(t-first)<=75 for t,reason in truth))
        orders = []
        for folder, tr in ((a, ar), (b, br)):
            pos = tr[:,1:10].reshape(-1, 3, 3)
            z0 = np.array(read(folder/"initial.json")["xyz"])[:,2]
            lifted = [(int(indices[0])+1, name) for j, name in enumerate(NAMES)
                      if len(indices := np.flatnonzero(pos[:,j,2] - z0[j] > .025))]
            orders.append(sorted(lifted))
        first_text = ""
        if first is not None:
            first_text = next(r["direct"]["instruction"] for r in read(b/"interventions.json") if r["step"]==first)
        first_a=lines(a/"chunks.jsonl")[0]
        cases.append(dict(seed=seed, A_steps=len(ar), B_steps=len(br), first_cue=first,
                          first_reason=event[1] if event else None, first_instruction=first_text,
                          truth_agrees_with_first=agreement if event else None,
                          first_true_alarm=truth[0] if truth else None,
                          first_true_alarm_view=first_truth_view,
                          bare_success_despite_true_alarm=a_alarms.get(seed),
                          first_batch_sizes={g: sorted(first_batches[g].get(seed, ())) for g in ("A", "B")},
                          visual_alarm_count=len(visible), corrections=cue_info, first_input_equal=input_checks,
                          first_noise_equal=first_a["noise_seed"]==chunks[0]["noise_seed"],
                          first_instruction_equal=first_a["instruction"]==chunks[0]["instruction"],
                          first_action_chunk_max_abs=round(delta, 6),
                          divergence_3cm=first_separation(ar, br, stop, .03),
                          divergence_5cm=first_separation(ar, br, stop, .05),
                          lift_order_A=orders[0], lift_order_B=orders[1], B_failure=fails[seed]))
    replay_dir=formal.parents[2]/"base-cue-counterfactual"
    for case in cases:
        trial=replay_dir/f'physical-{case["seed"]}.json'
        if trial.is_file():
            case["same_state_50_actions"]=read(trial)
        fixed=replay_dir/f'fixed-physical-{case["seed"]}.json'
        if fixed.is_file():
            case["fixed_source_50_actions"]=read(fixed)["fixed"]
    return dict(cases=cases, source_exposures=exposures, paired_counts=pair["paired_counts"])


def page(formal, data):
    sections = []
    for r in sorted(data["cases"], key=lambda x: (x["first_cue"] is None, x["seed"])):
        seed, t = r["seed"], r["first_cue"]
        a, b = (formal/c/f"seed-{seed}" for c in ("A", "B"))
        shots = []
        if t is not None:
            first = r["corrections"][0]
            valid = {True:"在指定块轮廓内", False:"在指定块轮廓外", None:"该帧未辨清指定块轮廓"}[first["inside_named_sam_mask"]]
            reason = REASON.get(r["first_reason"],r["first_reason"])
            summary = f'第 {t} 步因{reason}报警。要求{ARM[first["arm"]]}抓{OBJECT[first["commanded"]]}，抓点{valid}。'
            desc = html.escape(r["first_instruction"])
            min_cm = first["closest_cm_on_source"]
            if min_cm is not None:
                summary += f' 策略带着此抓点执行 {first["source_actions"]} 步，这段指定手与该块中心最近 {min_cm} 厘米。'
            with np.load(b/f"input-{t:04}.npz") as obs:
                shots.extend([figure(f"RPent 第 {t} 步 · 原图", obs["head"]),
                              figure("同一刻 · 策略实收标记图", obs["model_head"])])
            subtitle = f'纠正 {len(r["corrections"])} 次'
        else:
            subtitle = "全程零召回"
            desc = ""
            summary = "两边全程使用相同的整任务文字和原图。"
            if r["first_true_alarm"]:
                unseen=r["first_true_alarm"][0]
                known=r["first_true_alarm_view"]["identified"]
                summary+=f' 真值回放在第 {unseen} 步发现异常，当时视觉获得 {len(known)}/3 块的有效位置。'
            first_div = (r["divergence_3cm"] or [150])[0]
            common = {p.name for p in a.glob("input-*.npz")} & {p.name for p in b.glob("input-*.npz")}
            snap = min(common, key=lambda name: abs(int(name[6:-4])-first_div))
            for path, label in ((a,"裸跑"), (b,"RPent")):
                with np.load(path/snap) as obs:
                    shots.append(figure(f"{label} 第 {int(snap[6:-4])} 步", obs["model_head"]))
        for path, label, step in ((a,"裸跑终局 · 排对",r["A_steps"]), (b,"RPent 终局 · 未排对",r["B_steps"])):
            with Image.open(path/"final.png") as img:
                shots.append(figure(f"{label} · 第 {step} 步", img))
        end = "、".join(FAILED[k] for k in r["B_failure"]["unmet_terminal"])
        d = r["divergence_3cm"]
        diff = f'第 {d[0]} 步起，{OBJECT[d[1]]}在两条轨迹中连续 10 步相距超过 3 厘米。' if d else ""
        seq = "　·　".join(f'{label}顺序　'+" → ".join(f'{OBJECT[n]}({step})' for step,n in r[key])
                        for label,key in (("裸跑抬块","lift_order_A"),("RPent 抬块","lift_order_B")))
        controls=r.get("same_state_50_actions",{})
        trial=""
        if controls and all(x["status"]=="scored" for x in controls.values()):
            plain, guided=controls["plain"],controls["guided"]
            outcome=lambda branch: "抬起了指定块" if branch["target_lift"] else "未抬起指定块"
            trial=(f'<p><b>同一现场重放 50 步</b>　保留原图、整任务文字时手距目标最近 {plain["min_hand_distance_cm"]} 厘米，{outcome(plain)}。'
                   f'换成当时发出的图文后最近 {guided["min_hand_distance_cm"]} 厘米，{outcome(guided)}。</p>')
        if r["first_cue"] and first["named_source_test"]["decision"]=="replaced_with_named_mask":
            repair=first["named_source_test"]
            before=first["centre_distances_px"][first["commanded"]]
            trial+=f'<p>回放修订把抓点对准指令所说的积木，距投影中心从 {before} 像素降至 {repair["target_distance_px"]} 像素。</p>'
            fixed=r.get("fixed_source_50_actions")
            if fixed and fixed["status"]=="scored":
                lift="抬起了目标块" if fixed["target_lift"] else "未抬起目标块"
                trial+=f'<p>保留相同文字和放点，只换到修正的抓点，实跑 50 步后手到目标最近 {fixed["min_hand_distance_cm"]} 厘米，{lift}。</p>'
        if r["first_cue"] and first.get("approach_alert"):
            alert=first["approach_alert"]
            trial+=f'<p>新增的手部进度检查在第 {alert["step"]} 步会召回 agent，当时手距目标约 {alert["distance_cm"]} 厘米。</p>'
        sections.append(f'<section id="s{seed}"><h2>{seed} · {subtitle}</h2><p>{summary}</p><div class="grid">{"".join(shots)}</div>'
                        f'<p>{diff} RPent 终局未满足{end}。</p><small>{seq}</small>'+trial
                        +(f'<details><summary>当时发出的原指令</summary>{desc}</details>' if desc else "")+'</section>')
    return '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>尺寸排序 · 16 局成对复盘</title><style>*{box-sizing:border-box}body{font:16px/1.5 system-ui,sans-serif;background:#f4f5f1;color:#19332e;max-width:1450px;margin:24px auto;padding:0 20px}section{background:white;border:1px solid #d3dcd7;border-radius:8px;margin:15px 0;padding:15px}h1{font-size:26px}h2{font-size:20px;margin:0}p{margin:8px 0}.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px}figure{margin:0}img{width:100%;height:auto}figcaption,small{font-size:14px;color:#415851}details{margin-top:6px}@media(max-width:760px){.grid{grid-template-columns:repeat(2,1fr)}}</style>
<h1>尺寸排序 · 仅裸跑成功的 16 局</h1><p>每行是同一初景。前 9 局有纠正，后 7 局全程零召回。末两张始终是两组各自的终局。</p>
<p>9 局第一次纠正前，两边的积木已经走出了不同轨迹。其中 5 局收到首条纠正时，裸跑早已完成。</p>'''+"".join(sections)+"</html>"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("formal", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit = review(args.formal)
    if len(audit["cases"]) != audit["paired_counts"]["A_only"]:
        raise ValueError("Paired rows do not match the completed assessment")
    args.output.with_suffix(".json").write_text(json.dumps(audit, indent=2)+"\n")
    args.output.with_suffix(".html").write_text(page(args.formal, audit), encoding="utf8")
    print("reviewed",len(audit["cases"]),"paired scenes and",len(audit["source_exposures"]),"source cues")
