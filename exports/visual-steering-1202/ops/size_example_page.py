"""Make a small offline page from actual monitor acceptance records and policy inputs."""
import argparse
import base64
import html
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image


def figure(caption, rgb):
    buff=io.BytesIO()
    image=rgb if isinstance(rgb,Image.Image) else Image.fromarray(rgb)
    image.convert("RGB").save(buff,format="JPEG",quality=87)
    data=base64.b64encode(buff.getvalue()).decode()
    return f'<figure><img alt="{html.escape(caption)}" src="data:image/jpeg;base64,{data}"><figcaption>{html.escape(caption)}</figcaption></figure>'


def case_panel(record, root):
    case=root/record["case"]
    seed,steps=record["seed"],record["steps"]
    shots=[figure("初景 · 第 0 步",Image.open(case/"initial.png"))]
    first=next(iter(record["acted"]),None)
    if first:
        step=first["action"]
        shots.append(figure(f"召回 agent · 第 {step} 步",Image.open(case/f"alarm-{step}.png")))
        with np.load(case/f"input-{step:04}.npz") as data:
            shots.append(figure("同一时刻 · π0.5 实收的标记图",data["model_head"]))
        note=html.escape(first["instruction"])
        note+=f' 该次调用实际执行 {first["next_actions_executed"]} 个动作。'
    else:
        inputs=sorted(case.glob("input-*.npz"))
        for i in (len(inputs)//3,len(inputs)*2//3):
            with np.load(inputs[i]) as data:
                step=int(inputs[i].stem.split("-")[1])
                shots.append(figure(f"π0.5 自主执行 · 第 {step} 步",data["model_head"]))
        note="全程使用同一句整任务指令。"
    shots.append(figure(f"终局 · 第 {steps} 步",Image.open(case/"final.png")))
    result="排对" if record["native_success"] else "未排对"
    return (f'<section><h2>种子 {seed} · {result}</h2><p>{steps} 个动作，{record["calls"]} 次策略调用，'
            f'{record["callbacks"]} 次唤回 agent，{record["interventions"]} 次新指令。</p>'
            f'<div class="frames">{"".join(shots)}</div><p>{note}</p></section>')


def status_panel(path, failure_summary=None):
    if path is None:
        return ""
    snapshot = json.loads(path.read_bytes())
    runs = {r["run"].split("/")[-1]: r for r in snapshot["runs"]
            if r["run"].startswith("evaluation96/base/formal/")}
    lines = []
    review=path.parent/"training-review.json"
    chart=path.parent/"training-review.png"
    if review.is_file() and chart.is_file():
        data=json.loads(review.read_bytes())
        lines.append('<h3 id="loss-review">尺寸排序训练 · 逐步 loss</h3>')
        image=base64.b64encode(chart.read_bytes()).decode()
        lines.append(f'<img style="max-width:1080px" alt="四项训练的逐步动作 loss 及 100 步滑动均值" src="data:image/png;base64,{image}">')
        lines.append('<p>左列灰线是每步 loss，绿线是最近 100 步均值。右列放大最后 2,000 步，棕点是相邻 500 步的均值。各图单独标纵轴。</p>')
        names={"action-expert-raw":"动作专家","action-expert-guide":"指导动作专家"}
        names.update({f"prompt-{stage}-{n}":f"{text} {n} 行" for stage,text in (("task","排序"),("guide","指导")) for n in (8,16,32)})
        rows=[]
        for key,label in names.items():
            job=data["training"].get(key,{})
            if len(job.get("mean_per_500",[]))>=2:
                duration=job.get("timing",{}).get("mean_seconds")
                speed=f"{duration:.2f}" if duration else "—"
                selected=f'{job["selected"]:,}' if job.get("selected") else "待选"
                rows.append(f'<tr><td>{label}</td><td>{job["steps"]:,}</td><td>{job["mean_per_500"][-2]:.5f}</td>'
                            f'<td>{job["mean_per_500"][-1]:.5f}</td><td>{selected}</td><td>{speed}</td></tr>')
        lines.append('<table><tr><th>更新对象</th><th>已训步数</th><th>前一窗口 · 500步</th><th>末窗口 · 500步</th><th>评测存档</th><th>平均秒/步</th></tr>'
                     +''.join(rows)+'</table>')
        for key,res in data["evaluations"].items():
            if key.startswith("single-task-action-expert") or key.startswith("prompt-task"):
                name=html.escape(key.rsplit("/",1)[0])
                mode="裸跑" if key.endswith("/A") else "RPent"
                lines.append(f'<p>{name} · {mode}　已完成 {res["n"]}/96，其中排对 {res["success"]} 局。</p>')
    comparison=path.parent/"recompute-comparison.json"
    if comparison.is_file():
        measured=json.loads(comparison.read_bytes())["modes"]
        rows=[]
        for number, row in measured.items():
            rows.append(f'<tr><td>{number}</td><td>{row["median_s"]:.3f}</td><td>{row["max_reserved_gib"]:.1f} GiB</td>'
                        f'<td>{row["max_loss_difference"]:.2g} / {row["max_gradient_difference"]:.2g} / '
                        f'{row["max_adam_prompt_difference"]:.2g}</td></tr>')
        lines.append('<h3 id="recompute">32 行软提示 · 减少反向重算</h3><p>同一存档、图像、动作和噪声。每项记录 20 个计时步，在两批数据上核对全部提示参数。</p>'
                     '<table><tr><th>保留层数</th><th>秒/步 · 中位数</th><th>每卡峰值显存预留</th>'
                     '<th>最大差 · loss / 梯度 / 更新后参数</th></tr>'+''.join(rows)+'</table>')
    audit=path.parent/"recovery-audit.json"
    if audit.is_file():
        data=json.loads(audit.read_bytes())
        base=data["rounds"]["base"]
        totals=base["by_status"]
        tried=sum(totals.get(key,0) for key in ("teacher_tried","admitted","native_success_pending_pack"))
        lines.append(f'<h3 id="teacher-review">真实失败恢复 · 基座 {base["failed_trajectories"]} 条</h3>'
                     f'<p>{tried} 条已有教师执行结论，其中 {totals.get("admitted",0)} 条成功入池。'
                     f'{totals.get("started_without_verdict",0)} 条只留下部分运行记录，{totals.get("unstarted",0)} 条尚未开跑。</p>')
        if (path.parent/"size-recoveries.html").is_file():
            lines.append('<p><a href="size-recoveries.html">已恢复轨迹</a> · <a href="size-recovery-pending.html">待恢复现场</a> · 每条四帧实图</p>')
        witness=path.parent/"size-384065-recovery.json"
        strip=path.parent/"size-384065-recovery.jpg"
        if witness.is_file() and strip.is_file():
            rec=json.loads(witness.read_bytes())
            image=base64.b64encode(strip.read_bytes()).decode()
            frames="、".join(map(str,rec["view_frames"]))
            lines.append(f'<p><b>384065</b>　右手暂放中块 → 左手移开大块 → 中块归位。第 {frames} 帧，'
                         f'共 {rec["actual_corrections"]} 个纠正动作，已通过终局并入池。</p>'
                         f'<img style="max-width:100%;height:auto" alt="384065 实际纠正的四个头相机画面" src="data:image/jpeg;base64,{image}">')
        rows=[]
        for case in base["cases"]:
            attempts=[a for a in case["attempts"] if a["physical_verdict"]]
            if not attempts:continue
            wins=[a for a in attempts if a["native_success"]]
            stages=list(dict.fromkeys(a["stage"] for a in attempts if a["stage"]))
            detail="、".join({"grasp_actor":"抓取","place_actor":"放置","move_by_displacement":"移动","back_to_origin":"撤臂"}.get(s,s) for s in stages)
            outcome=(f'已入池 · {wins[0]["actions"]} 个纠正动作' if wins and case["status"]=="admitted" else "原生成功，等待打包" if wins else "尚未救回")
            rows.append(f'<tr><td>{case["seed"]} · {"/".join(case["branches"])}</td><td>{len(attempts)}</td>'
                        f'<td>{html.escape(detail or "首试成功")}</td><td>{outcome}</td></tr>')
        lines.append('<details><summary>查看每条有执行结论的失败轨迹</summary><table><tr><th>种子与组别</th>'
                     '<th>有结论的尝试</th><th>曾卡住的阶段</th><th>结果</th></tr>'+''.join(rows)+'</table></details>')
    for key, name in (("A", "裸 π0.5"), ("B", "π0.5＋harness")):
        run = runs.get(key)
        if run:
            summary = f'结束 {run["completed"]}/{run["target"]} 局，已排对 {run["native_success"]} 局'
        else:
            summary = "排队中"
        lines.append(f"<p><b>{name}</b>　{summary}</p>")
    paired_path = path.parent / "evaluation96/base/formal/paired.json"
    if paired_path.exists():
        pair = json.loads(paired_path.read_bytes())
        counts = pair["paired_counts"]
        lines.append(f'<p>同一初景下，两组都排对 {counts["both"]} 局，仅裸跑排对 {counts["A_only"]} 局，'
                     f'仅 harness 排对 {counts["B_only"]} 局，两组都失败 {counts["neither"]} 局。</p>')
        called = pair["paired_by_actual_correction"]["with_correction"]
        lifts = pair["grasp_commands"]["following_lift"]
        lines.append(f'<p>harness 有 {sum(called.values())} 局实际发出新指令。'
                     f'带抓点的指令发出后，到下次指令或回合结束，观察到指定手抬起目标块 {lifts["target_lift"]} 次，'
                     f'抬起其他块 {lifts["other_lift"]} 次，未观察到抬起 {lifts["no_observed_lift"]} 次。</p>')
        mask = pair["grasp_commands"]["by_named_sam_mask"]["inside"]
        lines.append(f'<p>{sum(mask.values())} 次抓点位于当时可见的目标 SAM 轮廓内，其中 '
                     f'{mask.get("no_observed_lift",0)} 次未观察到抬起。'
                     f'仅 harness 排对的 {counts["B_only"]} 局中，有 {called["B_only"]} 局实际收到纠正。</p>')
        clear = pair["grasp_commands"]["inside_mask_not_preheld_at_least_50_actions"]
        if clear.get("n"):
            lines.append(f'<p>挑出目标尚未在闭合的手边举起、且指令至少执行了 50 步的准点抓取，共 {clear["n"]} 次。'
                         f'其中 {clear.get("no_lift_never_near",0)} 次指定手始终离目标中心超过 7.5 厘米，'
                         f'{clear.get("target_lift",0)} 次明确抬起目标。</p>')
        for outcome, title in (("B_only", "仅 harness 排对"), ("A_only", "仅裸跑排对")):
            example = next((scene for scene in pair["scenes"] if scene["outcome"] == outcome
                            and scene["diagnosis"]["corrections"]), None)
            if example:
                seed = example["B"]["seed"]
                scene_dir = f"seed-{seed}"
                bare, guided = (paired_path.parent / group / scene_dir for group in ("A", "B"))
                correction = example["diagnosis"]["corrections"][0]
                step = correction["step"]
                with Image.open(guided / f"alarm-{step}.png") as observation, \
                     np.load(guided / f"input-{step:04}.npz") as policy, \
                     Image.open(bare / "final.png") as a, Image.open(guided / "final.png") as b:
                    shots = [figure(f"第 {step} 步 · 召回时的原图", observation),
                             figure("同一步 · 策略实际收到的头图", policy["model_head"]),
                             figure("裸跑终局", a), figure("harness 终局", b)]
                lines.append(f'<h3>{title} · 种子 {seed}</h3><div class="frames">' + "".join(shots) + "</div>")
                if correction["source_uv"]:
                    objects = {"large":"大块", "middle":"中块", "small":"小块"}
                    target = objects[correction["commanded"]]
                    arm = {"left":"左手", "right":"右手"}[correction["arm"]]
                    technique = {"sam_box":"框选后用 SAM 取点","named_sam_mask":"用具名积木的当前 SAM 轮廓取点",
                                 "direct":"agent 直接选点"}.get(correction["point_method"],"选点")
                    result = ("观察到该手抬起" + objects[correction["observed_lift"]]
                              if correction["observed_lift"] else "未观察到该手抬起积木")
                    lines.append(f'<p>第一次纠正要求{arm}抓{target}，{technique}。到下次纠正或本局结束时，{result}。</p>')
    if failure_summary:
        analysis = json.loads(failure_summary.read_bytes())
        if analysis["n"] == runs["A"]["completed"]:
            cases = analysis["by_trace_pattern"]
            partial = sum(cases.get(f"lifted_{n}_of_3", 0) for n in range(3))
            lines.append(f'<p>裸跑失败 {analysis["failures"]} 局。三块都曾抬起后，'
                         f'{cases.get("all_lifted_wrong_order", 0)} 局最终顺序错误，'
                         f'{cases.get("all_lifted_spacing_or_alignment", 0)} 局间距或对齐未过。'
                         f'另有 {partial} 局未抬齐三块。抬起按比初始位置高 2.5 厘米计。</p>')
            images = []
            for key, label in (("all_lifted_wrong_order", "大小顺序错"),
                               ("all_lifted_spacing_or_alignment", "间距或对齐偏"),
                               ("lifted_2_of_3", "仅抬起两块"), ("lifted_0_of_3", "未抬起积木")):
                example = next((r for r in analysis["cases"] if r["pattern"] == key), None)
                if example:
                    capture = failure_summary.parent / "base/formal/A" / f'seed-{example["seed"]}' / "final.png"
                    with Image.open(capture) as terminal:
                        images.append(figure(f'{label} · {cases[key]} 局 · 样例 {example["seed"]}', terminal))
            lines.append('<div class="frames">' + "".join(images) + "</div>")
    raw_fit = path.parent / "training/action-expert-raw"
    curve_file = raw_fit / "fit-curve.json"
    if curve_file.exists() and (raw_fit / "fit-curve.png").exists():
        curve = json.loads(curve_file.read_bytes())
        lines.append(f'<h3 id="raw-fit">普通单任务专家 · 只更新动作专家</h3><p>从 Sidney 多任务权重开始，官方 50 条示教，总 batch 32。'
                     f'曲线记录到第 {curve["last_update"]} 次更新，每 500 步保存一份权重。</p>')
        if curve.get("sampling"):
            s=curve["sampling"]
            d=s["draws"][-1]
            lines.append(f'<p>{s["starts"]:,} 个动作窗口起点，相当于每 {s["steps_per_nominal_pass"]:.1f} 步抽一遍的数据量。'
                         f'第 {d["step"]:,} 步共抽 {d["draws"]:,} 次，覆盖 {d["distinct_starts"]:,} 个不同起点'
                         f'（{d["distinct_starts"]/s["starts"]:.1%}）。</p>')
        history=raw_fit/"checkpoint-loss-history.json"
        if history.is_file():
            scores=json.loads(history.read_bytes())
            values=" → ".join(f'{scores[s]:.5f}' for s in sorted(scores,key=int))
            lines.append(f'<p>每 500 步的平均动作 loss 依次为 {values}。</p>')
        choice=raw_fit/"selected-by-loss.json"
        if choice.is_file():
            checkpoint=json.loads(choice.read_bytes())["step"]
            lines.append(f'<p>按存档前 500 步的平均训练 loss 选择第 {checkpoint} 步做正式评测。</p>')
            for run in snapshot["runs"]:
                if run["run"] in (f"evaluation96/single-task-action-expert-{checkpoint}/formal/A",
                                  f"evaluation96/single-task-action-expert-{checkpoint}/formal/B"):
                    condition="裸跑" if run["run"].endswith("/A") else "RPent"
                    lines.append(f'<p>普通专家{condition}已建立 {run["initialized"]}/{run["target"]} 个初景，'
                                 f'已结算 {run["completed"]} 局，其中 {run["native_success"]} 局排对。</p>')
        elif snapshot.get("training"):
            job=next(row for row in snapshot["training"] if row["job"]=="action-expert-raw")
            lines.append(f'<p>普通专家最近完整存档为第 {job["last_complete"]:,} 步，训练目标 {job["target"]:,} 步。'
                         '动作专家每 500 步存档，软提示每 100 步存档。</p>')
        with Image.open(raw_fit / "fit-curve.png") as plot:
            caption=("灰线为每次真实更新的动作 loss，绿线为最近 50 步均值。右图放大最后 500 步。"
                     if curve.get("step_losses") else "已记录的训练动作 loss。")
            lines.append('<div style="max-width:680px">' + figure(caption,plot) + '</div>')
    live=path.parent/"action-expert-status.json"
    if live.is_file():
        report=json.loads(live.read_bytes())
        job=report["training"][0]
        lines.append('<h3 id="batch">双卡 batch 与训练速度</h3>')
        if job.get("median_update_seconds"):
            dt=job["median_update_seconds"]
            lines.append(f'<p>普通动作专家正式 B32，每卡 16，最近 {job["timed_updates"]} 次更新的中位耗时为 '
                         f'{dt:.3f} 秒，约 {32/dt:.1f} 个动作窗口/秒。记录时间 {report["time"]}。</p>')
        lines.append('<p>此前的全参数 SFT 短测，B16、B32、B64 分别处理 22.60、31.11、29.21 个窗口/秒。</p>')
        fast=job.get("fast_disk")
        if fast:
            lines.append(f'<h3 id="storage">动作专家存档</h3><p>/data 最近第 {fast["latest"]:,} 步，'
                         f'最低平均 loss 第 {fast["best"]:,} 步。同一步只保留一份。'
                         '/data2 每 1,000 步长期归档，每 500 步保留一项 loss 记录。软提示每 100 步存档。</p>')
    evidence=path.parent/'recovery-model-evidence.json'
    if evidence.is_file():
        actual=json.loads(evidence.read_bytes())
        phys=actual['physics']['cube-faces-v3']
        wins=sum(v['native_success'] for v in phys.values())
        lines.append(f'<h3 id="recovery-cases">同一失败现场怎样救回</h3><p>384073 的大块侧翻后，旧抓姿随之旋转了 90°。'
                     '从原来的第 400 步接手，教师按实际朝上的方块面重算抓姿，132 个纠正动作后原生判定成功。'
                     f'采用相同改动的 {len(phys)} 个已知失败现场中，{wins} 个通过原生判定。</p>')
        captions=('第 400 步 · 实际介入画面','旧教师 · 两臂抓姿均不可达','新教师 · 已提起，开始放置','新教师 · 最后一次动作前')
        lines.append('<div class="frames">'+''.join(figure(caption,Image.open(path.parent/f'size-recovery-384073-view-{i}.jpg'))
                   for i,caption in enumerate(captions))+'</div>')
        lines.append('<h3 id="recovery-cost">一次服务器 Codex 诊断花多少</h3><p>每档看相同的三个真实失败，'
                     '下表按实际输入、缓存和输出量折算标准 credits。七种不同的可执行建议逐一跑过旧教师，均未救回。'
                     '正常恢复直接走官方代码，常规诊断用 Luna 中档，复杂放置用 Terra 中档。</p>')
        costs=sorted(actual['models']['tested'],key=lambda v:v['mean_credits'])
        lines.append('<table><tr><th>模型</th><th>推理档</th><th>平均 credits／次</th><th>平均秒数</th></tr>'+''.join(
            f'<tr><td>{html.escape(v["model"])}</td><td>{html.escape(v["effort"])}</td><td>{v["mean_credits"]:.3f}</td><td>{v["mean_seconds"]:.1f}</td></tr>' for v in costs)+'</table>')
    pool_path=path.parent/"pool-inventory.json"
    if pool_path.is_file():
        inventory=json.loads(pool_path.read_bytes())
        pools=inventory["pools"]
        lines.append(f'<h3 id="base-pools">已锁定训练清单</h3><p>原图 {pools["raw"]["trajectories"]} 条，'
                     f'带标记 {pools["marked"]["trajectories"]} 条，成功恢复 {pools["recovery"]["trajectories"]} 条。'
                     '一条成功轨迹可同时出现在原图池和标记池。</p>')
        base=inventory["initial_base"]
        if "packed" in base:
            packed=base["packed"]
            lines.append(f'<p>首轮基座两组共 {base["total_executions"]} 次执行。去重后 {base["unique_success"]} 条自然成功，'
                         f'{base["teacher_entries"]} 条进入教师恢复。此轮已打包原图 {packed["raw"]} 条、'
                         f'标记 {packed["marked"]} 条、成功恢复 {packed["recovery"]} 条。</p>')
            counts_file=path.parent/"feedback/base/natural-label-summary.json"
            if counts_file.is_file():
                counts=json.loads(counts_file.read_bytes())
                lines.append(f'<p>已从 {counts["with_labels"]} 条真实成功的 {counts["raw_frames"]:,} 帧中'
                             f'定位 {counts["grasp_intervals"]} 段抓放，{counts["guided_eligible_starts"]:,} 个起点可配细指令和点。'
                             '三相机逐动作图像按回合重放补齐。</p>')
    when = html.escape(snapshot["time"][5:16].replace("T", " "))
    return f"<section><h2>正式评测 · {when} 北京时间</h2>" + "".join(lines) + "</section>"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--status", type=Path, help="Embed a timestamped snapshot from the fresh 96-scene queue")
    p.add_argument("--failure-summary", type=Path, help="Optional measured bare-policy failure counts")
    a=p.parse_args()
    cases=json.loads(a.receipt.read_bytes())["cases"]
    quiet=min((c for c in cases if c["native_success"] and not c["callbacks"]),key=lambda r:r["seed"])
    corrected=min((c for c in cases if c["acted"]),key=lambda r:r["seed"])
    panels=case_panel(quiet,a.receipt.resolve().parent)+case_panel(corrected,a.receipt.resolve().parent)
    a.output.write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>尺寸排序 · 监视器实跑</title>
<style>*{box-sizing:border-box}body{max-width:1450px;margin:24px auto;background:#f7f7f3;color:#172e2b;padding:0 24px;font:16px system-ui,sans-serif}h1{font-size:27px}h2{font-size:20px}section{background:white;border:1px solid #ced6ce;border-radius:8px;margin:16px 0;padding:14px 18px}p{line-height:1.6;margin:8px 0}.frames{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px}figure{margin:0}img{width:100%;display:block;border-radius:4px}figcaption{margin:5px 0;color:#39564f;font-size:14px}@media(max-width:800px){.frames{grid-template-columns:repeat(2,minmax(0,1fr))}body{padding:0 10px}}</style>
<h1>尺寸排序 · 评测与监视器实跑</h1><p><a href="size-subtask-gallery.html">官方 50 条 · 每条四帧看换块边界</a></p>''' + ('<p><a href="size-recoveries.html">真实失败恢复 · 全部已入池轨迹</a></p>'
        if (a.output.parent/"size-recoveries.html").is_file() else "") + ('<p><a href="size-96-a-only-review.html">仅裸跑成功的 16 局 · 同初景逐局对照实图</a></p>'
        if (a.output.parent/"size-96-a-only-review.html").is_file() else "") + status_panel(a.status, a.failure_summary)
                        +"<p>下面是两条开发轨迹。四张图从左到右按实际执行顺序排列。</p>"
                        +panels+"<p>各取一条满足条件且种子编号最小的轨迹。</p></html>",encoding="utf-8")


if __name__=="__main__":
    main()
