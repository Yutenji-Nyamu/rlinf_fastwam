"""Generate the self-contained Dojo GRPO dashboard from local receipts or its portable summary."""
import argparse
import json
from collections import Counter
from html import escape
from math import ceil
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
TEAL, BLUE, ORANGE, GRAY, PURPLE = "#007b74", "#275fa3", "#b64b25", "#8c989b", "#8650a0"

def read(path):
    return json.loads(path.read_bytes())

def compact(source):
    learned = read(source/"learning.json")
    systems = read(source/"systems.json")
    live = read(source/"collect.json")
    # Latest two full checkpoints bound one learner round, including a handoff
    # immediately after saving and before the learner flushes TensorBoard.
    checkpoints = {v["step"]:v["time"] for v in [*learned["checkpoint"], *live["checkpoint"]]}
    training = {v["round"]: v for v in learned["train_scalar"]}
    for step, end in sorted(checkpoints.items()):
        if step in training or step - 1 not in checkpoints:
            continue
        start = checkpoints[step - 1]
        batches = [[v for v in c["waves"] if v["mode"] == "train" and start < v["time"] <= end] for c in live["cards"].values()]
        if len(batches) == 2 and all(len(b) == 2 and all(len(x["rows"]) == 32 for x in b) for b in batches):
            training[step] = dict(round=step, won=sum(row["success"] for b in batches for wave in b for row in wave["rows"]), source="native")
    oracle = read(source/"poll.json")["sampler"]
    pool = len(systems["pools"]["train"])
    groups = systems["groups"]
    horizon = len(oracle["uninterrupted_65"]["counts"])
    assert horizon == pool and oracle["uninterrupted_65"]["groups"] == 65 * 16
    matched = []
    for key, recs in groups.items():
        first = recs[0]["ids"]
        matched.append(dict(gpu=int(key), waves=len(recs), combinations=len({tuple(r["ids"]) for r in recs}),
                            first_repeats=sum(r["ids"] == first for r in recs)))
    treated = Counter(i for recs in groups.values() for r in recs[:130] for i in r["ids"])
    ideal = oracle["uninterrupted_65"]["counts"]
    assert sum(ideal) == treated.total()
    temporal_groups = []
    for row in learned["rounds"]:
        key = str(row["round"] - 1)
        duration, end = live["tb"]["time/step"][key]
        ids = [i for recs in groups.values() for item in recs if end-duration-2 <= item["time"] <= end+2 for i in item["ids"]]
        if len(ids) == 16:
            temporal_groups.append(ids)
    stage = lambda r: {k:r[k] for k in ("round","success","n","at","bottles","standard25","paired","time_after_third")}
    p_keys = ("rounds","success","n","bottles","at","groups","mixed","chunks","signal_chunks","final_groups_per_round","avg_abs_wave_rate_gap")
    history = learned["history"]
    return dict(checkpoint=max(checkpoints),training=[training[k] for k in sorted(training)],evals=list(map(stage,learned["eval"])),
        missing=[i for i in range(1,max(checkpoints)+1) if i not in training],round_s=learned["current_cost"],early={k:learned["periods"]["early"][k] for k in p_keys},
        late={k:learned["periods"]["late"][k] for k in p_keys},
        past={k:history[k] for k in ("terminal","terminal_frozen_repeats","quarter","official_whole")},
        rt={k:history[k]["eval"] for k in ("rt128","rt256")},
        sampler=dict(pool=pool, eval_pool=oracle["eval_pool_size"],matched=matched, actual=[treated[i] for i in range(pool)],ideal=ideal,
                     logged_rounds=len(temporal_groups),logged_coverage=len({i for ids in temporal_groups for i in ids}),
                     per_round=[f(len(set(ids)) for ids in temporal_groups) for f in (min,median,max)] if temporal_groups else []))

def numlist(rows, field, den):
    return [(r["round"],100*r[field]/den) for r in rows]

def chart(label, series, *, xmax, ymax=100, yfmt="%", marks=(), show_all=True, height=246):
    width, left, right, top, bottom = 850, 52, 22, 24, 36
    inner_w, inner_h = width-left-right, height-top-bottom
    xx = lambda i: left + i/xmax*inner_w
    yy = lambda y: top + (1-y/ymax)*inner_h
    bits=[f'<svg class="chart" role="img" aria-label="{escape(label)}" viewBox="0 0 {width} {height}"><title>{escape(label)}</title>']
    for j in range(5):
        val = ymax*j/4
        bits.append(f'<path d="M{left} {yy(val):.1f}h{inner_w}" stroke="#dce1de"/><text x="{left-8}" y="{yy(val)+4:.1f}" text-anchor="end">{val:g}{yfmt}</text>')
    stride = 10 if xmax <= 95 else 20
    for i in range(0,int(xmax)+1,stride):
        bits.append(f'<text x="{xx(i):.1f}" y="{height-13}" text-anchor="middle">{i}</text>')
    bits.append(f'<text x="{width-5}" y="{height-13}" text-anchor="end">轮</text>')
    for n,v in marks:
        bits.append(f'<path d="M{xx(n):.1f} {top-3}v{inner_h+3}" stroke="#889d94" stroke-dasharray="3 5"/><text x="{xx(n)+5:.1f}" y="14">{escape(v)}</text>')
    for tag, color, data, weight, dots in series:
        if not data: continue
        coords = " ".join(f"{xx(i):.1f},{yy(v):.1f}" for i,v in data)
        bits.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="{weight}" stroke-linecap="round" stroke-linejoin="round"/>')
        if dots:
            for i,v in data:
                bits.append(f'<circle cx="{xx(i):.1f}" cy="{yy(v):.1f}" r="{dots}" fill="{color}" stroke="white" stroke-width=".6"><title>{escape(tag)} · 第{i}轮 · {v:.1f}{yfmt}</title></circle>')
    bits.append('</svg>')
    if show_all:
        bits.append('<div class="legend">'+''.join(f'<span><i style="background:{c}"></i>{escape(t)}</span>' for t,c,*_ in series)+'</div>')
    return ''.join(bits)

def table(cols,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join(f'<th>{escape(str(c))}</th>' for c in cols)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{escape(str(v))}</td>' for v in r)+'</tr>' for r in rows)+'</tbody></table></div>'

def rate(n,d):
    return f"{100*n/d:.1f}%"

def render(d):
    es,training = d["evals"],d["training"]
    first,last=es[0],es[-1]
    early,late=d["early"],d["late"]
    s=d["sampler"]; cp=d["checkpoint"]; top=ceil(cp/10)*10
    tr=numlist(training,"won",128); avg=[(tr[i][0],mean(v for _,v in tr[i-4:i+1])) for i in range(4,len(tr))]
    evalplot=chart("独立评估成功率", [("固定 32 局",TEAL,numlist(es,"success",32),3,5),("其中前 25 局",PURPLE,numlist(es,"standard25",25),1.5,3)],xmax=top,marks=[(40,"独评分进程")])
    trainplot=chart("训练采样成功率",[("逐轮 128 局","#9bb9d1",tr,1,2.3),("最近 5 个实测点",BLUE,avg,3,0)],xmax=top)
    hist=d["past"]
    old = lambda key,idx: sorted((int(k),100*(v[idx] if idx is not None else v)/32) for k,v in hist[key].items())
    histplot=chart("历史版本独评", [("整局成败",GRAY,old("terminal",None),1.9,3),
                 ("每瓶 0.25",BLUE,old("quarter",0),1.9,3),("官方累计分 · 整局更新",ORANGE,old("official_whole",0),1.9,3),
                 ("四阶段更新 · 本次",TEAL,numlist(es,"success",32),3,4)],xmax=max(90,top))
    latest="、".join(str(r["success"]) for r in es[-3:])
    score=lambda v:f"{v['success']}/{v['n']}"
    stage_table=table(["固定独评","投进 ≥1 瓶","≥2 瓶","≥3 瓶","进满 4 瓶","整局成功","平均瓶数"],
                      [[name,*v["at"],score(v),f"{v['bottles']:.2f}"] for name,v in [("原模型",first),("第 40 轮",next(x for x in es if x["round"]==40)),(f"第 {last['round']} 轮",last)]])
    dt=last["time_after_third"]
    ends="；".join(f'余 {v["range"][0]}–{v["range"][1]} 步的 {v["won"]}/{v["n"]} 局成功' for v in dt[1:])
    exec_key=lambda mode,r: d["rt"][mode].get(str(r),"—")
    rt_table=table(["历史 RT2 移药瓶 · 相同采样总数","3,840 局","7,680 局"], [
        ["128 局/轮",f"第 30 轮 {exec_key('rt128',30)}/32",f"第 60 轮 {exec_key('rt128',60)}/32"],
        ["256 局/轮",f"第 15 轮 {exec_key('rt256',15)}/32",f"第 30 轮 {exec_key('rt256',30)}/32"]])
    def tile(title,val,detail):return f'<div class="stat"><small>{title}</small><strong>{val}</strong><p>{detail}</p></div>'
    sampler_table=table(["现场采样器","已完成的批次","不同四布局组合","首批组合累计出现"],[[f"{a['gpu']} 卡",a["waves"],a["combinations"],f"{a['first_repeats']} 次"] for a in s["matched"]])
    act=sum(bool(x) for x in s["actual"]); ideal=sum(bool(x) for x in s["ideal"])
    ci=last["paired"]["paired_boot95"];paired=last["paired"];last_round=last["round"]
    ev_marks=" → ".join(str(x["success"]) for x in es)
    gaps="、".join(str(x) for x in d["missing"])
    markup=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Dojo 丢瓶子 · π0.5 GRPO 训练曲线</title><style>
    :root{{color-scheme:light;--ink:#192d29;--muted:#53665f;--line:#d6dfd9;--teal:#007b74}}*{{box-sizing:border-box}}body{{margin:0;background:#f8faf7;color:var(--ink);font:16px/1.6 'Segoe UI','Microsoft YaHei',sans-serif}}main{{max-width:1000px;margin:auto;padding:36px 40px 55px}}header{{border-bottom:2px solid #28463c;padding-bottom:17px}}h1{{font-size:clamp(26px,5vw,40px);line-height:1.15;margin:4px 0 14px;letter-spacing:-.055em}} h2{{font-size:24px;letter-spacing:-.04em;margin:0 0 8px}}h3{{font-size:16px;margin:21px 0 3px}}p{{margin:4px 0 10px}}header p,.muted,.note,small,footer{{color:var(--muted)}}.lead{{font-size:18px;max-width:56em}}.stats{{display:grid;grid-template-columns:repeat(3,1fr);margin:17px 0;border-bottom:1px solid var(--line);padding-bottom:16px;gap:22px}}.stat strong{{display:block;font-size:30px;letter-spacing:-.04em;line-height:1.25;color:#184d42}}.stat p,.note,footer,.legend{{font-size:13px}}.stat small{{display:block;margin-bottom:5px}}nav{{display:flex;flex-wrap:wrap;gap:14px;margin:8px 0 20px}}a{{color:#006b60;text-decoration:underline;text-underline-offset:3px}}section{{padding:18px 0 22px;border-bottom:1px solid var(--line)}}.chart{{width:100%;display:block;background:white;border:1px solid var(--line);border-radius:6px;padding:6px;margin-top:8px}}svg text{{font:12px 'Segoe UI','Microsoft YaHei',sans-serif;fill:#50665c}}.legend{{display:flex;flex-wrap:wrap;gap:14px;color:#465b52;margin:6px 0}}.legend i{{display:inline-block;width:20px;height:3px;margin:0 6px 3px 0}}table{{width:100%;border-collapse:collapse;margin:11px 0;font-size:14px;font-variant-numeric:tabular-nums}}td,th{{text-align:left;padding:8px 9px;border-bottom:1px solid var(--line);white-space:nowrap}}th{{font-weight:600;color:#39584a;background:#edf2ec}}.scroll{{overflow:auto}}footer{{margin-top:18px}}details summary{{color:#416354;cursor:pointer}}@media(max-width:640px){{main{{padding:20px 15px}}.stats{{gap:8px}}.stat strong{{font-size:23px}}.stat p{{font-size:12px}}.chart{{padding:1px}}}}
    </style><main><header><p>深圳 1 机 · GPU 5 / 6 · RoboDojo</p><h1>丢瓶子 · π0.5 GRPO</h1>
    <p class="lead">独评从低谷回升，最近三评为 {latest}/32。与原模型相比，最后一次净多成功 {last['success']-first['success']} 局。</p></header>
    <div class="stats">{tile("正式独评",score(last),f"第 {last_round} 轮，固定布局")}{tile("起点",score(first),"原始 π0.5，同一批布局")}{tile("训练进度",f"{cp} / 300","已完成的检查点")}</div>
    <nav><a href="#curves">训练与独评</a><a href="#stages">投瓶阶段</a><a href="#history">历史版本</a><a href="#sampler">布局与批量</a></nav>
    <section id="curves"><h2>训练与独立评估</h2><h3>独评 · 固定布局，逐步渲染</h3>{evalplot}
    <p>32 局原始成绩依次为 <b>{ev_marks}</b>。第 40 轮起，每卡独评从一个进程改为两个，每个进程负责 8 局。相同布局比较原模型和第 {last_round} 轮，{paired['gain']} 局转胜、{paired['loss']} 局转败。另一组同设置冻结模型复评为 18/32。</p>
    <details><summary>逐次独评分子、分母和时间口径</summary>{table(["轮","固定 32 局","其中前 25 局","平均进瓶"],[[v['round'],score(v),f"{v['standard25']}/25",f"{v['bottles']:.2f}"] for v in es])}
    <p class="note">前 25 局是上述 32 局的子集。按布局重采样，原模型至第 {last_round} 轮的成功率差值区间约 {ci[0]*100:+.1f} 至 {ci[1]*100:+.1f} 个百分点（95%）。该估计只涉及这批布局，评估进程设置的变化另行记录。</p></details>
    <h3>训练 · 每组同布局 8 局，每轮 128 局</h3>{trainplot}
    <p>前、后各 10 个可核对轮次分别成功 {early['success']}/{early['n']}（{rate(early['success'],early['n'])}）、{late['success']}/{late['n']}（{rate(late['success'],late['n'])}）。平均投瓶 {early['bottles']:.2f} → {late['bottles']:.2f}。训练采用分组布局、探索噪声和按动作块渲染，分数宜沿本条曲线比较。</p>
    <p class="note">逐轮记录来自学习器。存盘后立即切卡的轮次，可用相邻完整检查点之间两卡各两批、共 128 局的原始回执还原；这些点在下载数据中标为 native。5 点均线只平均有记录的轮次。缺少完整记录的轮次为 {gaps}。</p></section>
    <section id="stages"><h2>做到哪一步了？</h2>{stage_table}<p>第 {last_round} 轮，投到第三瓶的 {last['at'][2]} 局里有 {last['success']} 局最终成功。{ends}。这个关联提示应同时观察前三瓶的完成速度和第四瓶成功率。</p></section>
    <section id="history"><h2>同任务历史独评</h2>{histplot}
    <p>整局只看成败的旧版到第 80 轮为 11/32。每瓶给 0.25 时第 60 轮为 20/32，到第 90 轮为 17/32。改用官方累计进度分、仍按整局更新时，第 20 轮为 16/32。本次按阶段比较，前中段也有回落；第 50、60 轮连续 21/32。各版起点、布局采样和部分渲染设置有差异，比较以各自原模型为基准。</p></section>
    <section id="sampler"><h2>先把断点后的布局接对</h2><p>训练池有 {s['pool']} 个独立布局。每张卡一个批次抽 4 个布局，每个布局跑 8 局。两卡各取前 130 批，共 1,040 个布局组，实际覆盖 <b>{act}/{s['pool']}</b>；在 CPU 上按相同种子和同样抽取次数连续运行，覆盖 <b>{ideal}/{s['pool']}</b>。</p>{sampler_table}
    <p>真实索引含布局种子，两个布局同名时仍分开计数。只看能匹配训练标量的 {s['logged_rounds']} 轮，覆盖 {s['logged_coverage']} 个布局。每轮 16 个组，对应 {int(s['per_round'][0])}–{int(s['per_round'][2])} 个不同布局。重启后采样器反复回到序列开头，这会改变布局被抽中的次数；它对成功率的影响仍待同预算训练验证。</p>
    <h3>每轮该采 128 还是 256 局？</h3>
    <p>目前每轮 16 组，最近 10 个可核对轮次平均每轮有 {late['mixed'][3]/len(late['rounds']):.1f} 组能区分收尾成功和失败。改成 256 局，每轮可看 32 组，同时每次更新需等待两倍采样。256 局正式版从原模型起跑，沿用 128 局的布局抽样方式。比较时按相同累计轨迹数对齐，并记录重启次数。</p>
    {rt_table}<p class="note">两条历史运行属于 RT2 移药瓶。表格按累计轨迹数对齐，种子、运行条件和评估仍有差异。Dojo 是否受益于 256 局需要独立实测。</p></section>
    <footer><a href="metrics.json">下载曲线与分阶段统计</a> · <a href="https://github.com/RLinf/RLinf/blob/main/examples/embodiment/config/libero_spatial_grpo_openpi_pi05.yaml">RLinf π0.5 GRPO 配置</a> · <a href="https://arxiv.org/abs/2608.13026">Temporal GRPO</a></footer></main></html>'''
    return markup

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--source",type=Path,help="directory containing own raw receipts")
    parser.add_argument("--output",type=Path,default=HERE)
    args=parser.parse_args()
    data=compact(args.source) if args.source else read(HERE/"metrics.json")
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"metrics.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (args.output/"index.html").write_text(render(data),encoding="utf-8")

if __name__=="__main__":
    main()
