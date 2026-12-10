"""Read production TensorBoard events and draw independently scaled loss tails."""
import argparse
import csv
from datetime import datetime
import gzip
from pathlib import Path
import json
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator, SCALARS

JOBS = {"action-expert-raw":"Action expert", "prompt-task-8":"8-row prompt",
        "prompt-task-16":"16-row prompt", "prompt-task-32":"32-row prompt",
        "prompt-task-64-cspd-adamw":"64-row CSPD AdamW", "prompt-task-64-cspd-muon":"64-row CSPD Muon",
        "prompt-task-256-cspd-adamw":"256-row CSPD AdamW", "prompt-task-256-cspd-muon":"256-row CSPD Muon"}

def series(folder):
    values = {}
    for ident in sorted(folder.glob("launches/*/driver-identity.json")):
        pid = json.loads(ident.read_bytes())["pid"]
        for file in sorted((folder.parent/"tensorboard").glob(f"events.out.tfevents.*.{pid}.*")):
            event = EventAccumulator(str(file), size_guidance={SCALARS:0}).Reload()
            for tag in event.Tags()["scalars"]:
                if tag == "train/loss" or any(k in tag.lower() for k in ("grad_norm", "learning_rate", "/lr", "time/")):
                    points = values.setdefault(tag,{})
                    for x in event.Scalars(tag):
                        points[x.step+1]=(x.value,x.wall_time)
    return values

def render(folder, output):
    output.mkdir(exist_ok=True,parents=True)
    report={"time":datetime.now().astimezone().isoformat(timespec="minutes"), "jobs":{}}
    for job, title in JOBS.items():
        root=folder/job
        values=series(root)
        points=values.get("train/loss", {})
        if not points:
            continue
        if not all(np.isfinite(row[0]) for row in points.values()):
            raise ValueError(f"Non-finite recorded loss: {job}")
        x=np.arange(min(points), max(points)+1)
        missing=[int(n) for n in x if n not in points]
        y=np.array([points[n][0] if n in points else np.nan for n in x])
        fig,axes=plt.subplots(1,3,figsize=(12,3.3),layout="constrained")
        end=int(x[-1])
        for ax,width,legend in zip(axes,(len(x),5000,1000),("All updates","Latest 5,000","Latest 1,000")):
            first=max(int(x[0]),end-width+1)
            idx=x>=first
            if legend=="All updates" or len(x)<50:
                ax.plot(x[idx],y[idx],color="#778ca3",alpha=.27,lw=.45,rasterized=True)
            for k,col in ((50,"#178169"),(500,"#bc5913")):
                if k>len(x):
                    continue
                averages=np.convolve(y,np.ones(k)/k,"valid")
                steps=x[k-1:]
                keep=steps>=first
                ax.plot(steps[keep],averages[keep],label=f"{k}-step mean",lw=1.7,color=col)
            if legend=="All updates":
                ax.set_yscale("log")
            ax.ticklabel_format(style="plain",axis="x",useOffset=False)
            ax.set(title=legend,xlabel="Optimizer update")
            ax.grid(alpha=.18)
        axes[0].set_ylabel("Training loss (log scale)")
        axes[-1].legend(fontsize=7,loc="upper right")
        fig.suptitle(f"{title}  |  {end:,} updates",fontsize=12,fontweight="bold")
        fig.savefig(output/f"size-loss-{job}.png",dpi=145)
        plt.close(fig)
        with gzip.open(output/f"size-loss-{job}.csv.gz","wt",newline="") as handle:
            w=csv.writer(handle); tags=list(values);w.writerow(["update",*tags])
            for n in x:w.writerow([n,*[values[t].get(n,("",))[0] for t in tags]])
        checkpoints=[int(f.parent.name.split("_")[-1]) for f in root.glob("checkpoints/global_step_*/size_complete.json")]
        checkpoints.extend(int(f.parent.name.split("_")[-1]) for f in root.glob("evaluation-weights/global_step_*/inference-only.json"))
        stats={}
        for tag,v in values.items():
            last=max(v)
            stats[tag]={"latest":v[last][0],"first":v[min(v)][0],
                        "max":max(r[0] for r in v.values()),"at":{str(n):v[n][0] for n in (50,500,2500,5000,5001,10000,10001,15000) if n in v}}
        def windows(k):
            return [float(mean(a)) for a in (y[-3*k:-2*k],y[-2*k:-k],y[-k:]) if len(a)==k and np.isfinite(a).all()]
        def times(interval):
            times=[points[i][1]-points[i-1][1] for i in range(max(2,end-999),end+1) if i in points and i-1 in points and i%interval not in (0,1,2)]
            valid=[d for d in times if d>0]
            return median(valid) if valid else None
        report["jobs"][job]=dict(logged=end,recorded=len(points),missing=missing,saved=max(checkpoints,default=0),last_500=windows(500),
                                  last_1000=windows(1000),last_100=windows(100),
                                  regular_step_median_s=times(500 if job.startswith("action") else 100),
                                  scalars=stats,recipe=json.loads((root/"recipe.json").read_bytes()))
    from html import escape
    names={"action-expert-raw":"动作专家","prompt-task-8":"8 行软提示","prompt-task-16":"16 行软提示","prompt-task-32":"32 行软提示",
           "prompt-task-64-cspd-adamw":"64 行 · CSPD AdamW","prompt-task-64-cspd-muon":"64 行 · CSPD Muon",
           "prompt-task-256-cspd-adamw":"256 行 · CSPD AdamW", "prompt-task-256-cspd-muon":"256 行 · CSPD Muon"}
    sections=[]
    for job,row in report["jobs"].items():
        vals=" → ".join(format(v,".5f") for v in row["last_500"]) or "首个窗口积累中"
        if row["missing"]:
            vals += "。日志缺第 " + "、".join(map(str,row["missing"])) + " 步，图中留空"
        version=row["logged"]
        sections.append(f'<section><h2>{names[job]} <small>{version:,} 步</small></h2><p>最后三个 500 步窗口　{vals}　<a href="size-loss-{job}.csv.gz?v={version}">逐步记录</a></p><a href="size-loss-{job}.png?v={version}"><img src="size-loss-{job}.png?v={version}" alt="{names[job]}全程和末段 loss"></a></section>')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>尺寸排序 · 训练 loss</title>
<style>*{box-sizing:border-box}body{max-width:1440px;margin:auto;padding:20px;background:#f6f8fa;color:#152736;font:16px/1.55 system-ui,sans-serif}h1,h2,p{margin:0 0 .4em}h1{font-size:1.6rem}h2{font-size:1.1rem}small,p{color:#415568}section{background:white;margin:14px 0;padding:14px;border:1px solid #dbe2e7;border-radius:8px}img{width:100%;height:auto;display:block}a{color:#075b9c}footer{margin:1em 0}</style>
<main><h1>尺寸排序 · 单任务训练 loss</h1><p>记录时间 TIME。左图保留每一步，纵轴为对数。中图和右图分别放大最后 5,000 步和 1,000 步，纵轴按均线单独缩放。绿色为 50 步均值，橙色为 500 步均值。</p>SECTIONS</main></html>'''
    (output/"size-loss-scales.html").write_text(page.replace("TIME",escape(report["time"])).replace("SECTIONS","".join(sections)),encoding="utf-8")
    (output/"size-loss-review.json").write_text(json.dumps(report,indent=2)+"\n")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("training",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    render(args.training,args.output)
