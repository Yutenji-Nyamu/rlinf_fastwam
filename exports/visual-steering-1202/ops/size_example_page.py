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
    for key, name in (("A", "裸 π0.5"), ("B", "π0.5＋harness")):
        run = runs.get(key)
        if run:
            summary = f'结束 {run["completed"]}/{run["target"]} 局，已排对 {run["native_success"]} 局'
        else:
            summary = "排队中"
        lines.append(f"<p><b>{name}</b>　{summary}</p>")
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
<h1>尺寸排序 · 评测与监视器实跑</h1>''' + status_panel(a.status, a.failure_summary)
                        +"<p>下面是两条开发轨迹。四张图从左到右按实际执行顺序排列。</p>"
                        +panels+"<p>各取一条满足条件且种子编号最小的轨迹。</p></html>",encoding="utf-8")


if __name__=="__main__":
    main()
