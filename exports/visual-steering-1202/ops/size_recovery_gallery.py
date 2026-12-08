"""Build a standalone contact sheet for every admitted baseline recovery from the actual attempt."""
import argparse
import base64
from collections import Counter
from datetime import datetime
from html import escape
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image


ARMS = {"left": "左手", "right": "右手"}
BLOCKS = {"small": "小块", "middle": "中块", "large": "大块"}
STAGES = {"grasp_actor": "抓取", "place_actor": "放置", "move_by_displacement": "移动",
          "open_gripper": "松爪", "back_to_origin": "撤回"}
NOTES = {
    ("B",384077): "第 1200 步左手仍持大块。直接放置 31 步，随后在没有新动作的 180 个物理步内，大块落稳在桌面，排序持续通过。",
    ("A",384006): "第 450 步左手抓中块规划失败。回到第 420 步的真实抓持，右手暂放中块，左手摆正大块，再抓回中块归位。",
    ("B",384013): "原场景前后未对齐。回到第 170 步，依次调整大块和中块的位置，251 个纠正动作后排好。",
    ("A",384078): "第 650 步的释放前掉落报警触发接手。教师重新抓放中块，再将大块归位，260 个动作后排好。",
    ("A",384065): "右手已经握住中块。改用可达的临时落点，先让左手摆正大块，再把中块放回中槽。",
    ("A",384016): "左手闭合后大块只抬起 4.3 毫米。教师放开并改用右手，前一次抓空的动作单独保留。",
    ("A",384091): "第 450 步时中块已被推远。回到第 191 步、两只手尚未干扰中块的真实状态后接手。",
    ("A",384073): "大块侧翻约 90°。按当前朝上的面重新计算抓姿，沿同一失败轨迹继续。",
    ("A",384082): "旧教师用尽动作预算。改为直接执行官方路点，用正常物理时钟完成纠正。",
    ("B",384011): "方块上下翻转约 180°。教师按实际朝上的面计算抓姿。",
}
FAIL = {"order":"大小顺序错", "gap":"左右间隔过大", "row":"前后没对齐", "grip":"夹爪未全开"}
METHOD = {"stage":"临时让位再归位", "side":"换手重抓", "face":"按当前朝上面取抓姿",
          "earlier":"提前介入", "ticks":"修正路点执行", "approach":"接近时达到终局", "direct":"从当前阶段续做",
          "held":"从已有抓持直接放置","drop":"掉落报警后重新抓放"}
STATUS = {"partial":"部分执行记录", "infra":"设施中断", "new":"尚未开跑",
          "tried":"教师执行后仍未排对", "pack":"已排对待入池"}
ALARM = {"dropped_before_release":"释放前物体掉落", "final_unsorted":"首试终局未排好",
         "settled_neighbor_order_wrong":"静止后邻块未排好", "sustained_stall":"持续停滞"}
NEXT = {"regrasp":"定位后重新抓", "support":"核实支撑再释放", "reorder":"核占位后重排", "align":"调整间隔或对齐"}


def read(path):
    return json.loads(path.read_bytes())


def image_uri(image):
    out = BytesIO()
    image.convert("RGB").save(out, format="JPEG", quality=87, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode("ascii")


def figure(image, title, detail):
    return (f'<figure><img width="320" height="240" alt="{escape(title+"，"+detail)}" '
            f'src="{image_uri(image)}"><figcaption><b>{escape(title)}</b>'
            f'<small>{escape(detail)}</small></figcaption></figure>')


def action(row):
    if row["instruction"].startswith("Withdraw"):
        return ARMS[row["arm"]]+"撤回"
    return ARMS.get(row["arm"], "") + STAGES.get(row["stage"], row["stage"]) + BLOCKS.get(row["block"], "")


def middle_row(rows, seed, branch):
    """Show the distinguishing physical correction, falling back to an actual placement midpoint."""
    if (branch, seed) == ("A", 384016):
        choices = [i for i, r in enumerate(rows) if r["arm"] == "right" and r["block"] == "large"
                   and r["stage"] == "move_by_displacement"]
        if choices:
            return choices[-1]
    if (branch, seed) == ("A", 384065):
        choices = [i for i, r in enumerate(rows) if r["arm"] == "right" and r["block"] == "middle"
                   and r["stage"] == "place_actor" and i < len(rows) // 2]
        if choices:
            return choices[-1]
    choices = [i for i, r in enumerate(rows[1:-1], 1) if r["stage"] in ("move_by_displacement", "place_actor")
               and not r["instruction"].startswith("Withdraw")]
    return min(choices or range(1, len(rows)-1), key=lambda i: abs(i - len(rows)*.52))


def panel(item, receipt, moves, audit):
    entry = receipt["pools"]["recovery"]
    trial = Path(entry["root"]).parents[1]
    success = read(trial / "native-success.json")
    source = Path(success["source"])
    seed, branch = item["seed"], source.parent.name
    initial_result = read(source / "result.json")
    trace = trial / "native_steps/teacher"
    rows = [json.loads(line) for line in (trace / "steps.jsonl").read_bytes().splitlines()]
    if (source.as_posix() not in item["origins"] or initial_result["native_success"] or
            not success["native_success"] or not rows[-1]["episode_status"]["eval_success"]):
        raise ValueError(f"Inconsistent original or recovered endpoint for {source}")
    start = rows[0]["before_action_count"]
    if start != success["prefix"] or rows[-1]["before_action_count"] + 1 != start + len(rows):
        raise ValueError(f"Discontinuous correction for {source}")
    one=moves.get("single_grasp",{})
    only_approach=bool(one and one["minimum_open"]>.8 and one["height_range_mm"]<2)
    indices = [0, middle_row(rows, seed, branch), len(rows)-1]
    with Image.open(source / "final.png") as img:
        images = [figure(img, "首试失败", f'原策略终局 · 第 {initial_result["steps"]} 步')]
    for label, idx in zip(("回到介入帧", "教师纠正", "排好前的最后一帧"), indices):
        row = rows[idx]
        with np.load(trace / row["arrays"], allow_pickle=False) as arrays:
            img = Image.fromarray(arrays["head"])
            detail = f'第 {row["before_action_count"]} 步 · ' + action(row)
            if only_approach:
                detail=f'第 {row["before_action_count"]} 步 · {ARMS[row["arm"]]}开爪接近{BLOCKS[row["block"]]}'
            if idx == len(rows)-1:
                detail = f'第 {row["before_action_count"]} 步 · 下一动作通过官方判定'
            images.append(figure(img, label, detail))
    supervised = sum(b-a for a,b in success["spans"])
    if supervised > len(rows):
        raise ValueError(f"Too many supervised steps for {source}")
    first_blocks = list(dict.fromkeys(BLOCKS[r["block"]] for r in rows
                         if r["stage"] in ("grasp_actor","place_actor") and r["block"] in BLOCKS))
    note = NOTES.get((branch, seed), "教师依次处理" + "、".join(first_blocks) + "，直至三块通过官方排序判定。")
    methods=[]
    operations=moves["stages"]
    if any(p["temporary"] and p["stage"]=="place_actor" and
           any(g["stage"]=="grasp_actor" and g["block"]==p["block"] for g in operations[i+1:])
           for i,p in enumerate(operations)):
        methods.append("stage")
    if len(operations)==1 and operations[0]["stage"]=="place_actor" and read(trial/"entry.json").get("reason")=="held_at_policy_endpoint":
        methods.append("held")
    if item["entry"].get("reason")=="dropped_before_release" and any(r["stage"]=="grasp_actor" for r in operations):
        methods.append("drop")
    if moves["failed_lifts"]:
        methods.append("side")
    if start < item["entry"]["prefix"] or any(a["native_success"] and a["prefix"]==start and a["original_prefix"] is not None
           and a["original_prefix"]>start for a in audit["attempts"]):
        methods.append("earlier")
    if (branch,seed) in {("A",n) for n in (384037,384043,384047,384062,384071,384073,384089)}|{("B",384011)}:
        methods.append("face")
    if (branch,seed)==("A",384082):
        methods.append("ticks")
    if only_approach:
        methods.append("approach")
        note=(f'{ARMS[one["arm"]]}接近{BLOCKS[one["block"]]}时触发了官方终局。'
              f'全程夹爪保持张开，目标块高度变化 {one["height_range_mm"]:.1f} 毫米。')
    methods=methods or ["direct"]
    title = f'{seed} · ' + ("裸策略" if branch == "A" else "RPent")
    key = f"{branch}-{seed}"
    issues=moves["endpoint_issues"]
    tags="、".join(FAIL[k] for k in issues) or "终局真值待核"
    how="、".join(METHOD[k] for k in methods)
    card = (f'<article id="{key}" data-fail="{" ".join(issues)}" data-how="{" ".join(methods)}"><h2>{title}</h2>'
            f'<div class="type">首试末帧 · {tags}　｜　已实做 · {how}</div><p>{escape(note)}</p><div class="frames">{"".join(images)}</div>'
            f'<div class="counts">接手后实际执行 {len(rows)} 步 · 用于正监督 {supervised} 步</div></article>')
    return (branch, seed), title, key, card


def pending_panel(item, moves, audit):
    source=Path(item["origins"][0])
    seed, branch=item["seed"],source.parent.name
    title=f'{seed} · ' + ("裸策略" if branch=="A" else "RPent")
    key=f"{branch}-{seed}"
    prefix=item["entry"]["prefix"]
    alarm=item["entry"].get("observed_step",prefix)
    result=read(source/"result.json")
    files={int(p.stem.split("-")[-1]):p for p in source.glob("input-*.npz")}
    with Image.open(source/"initial.png") as img:
        shots=[figure(img,"首试初景","第 0 步")]
    used={0}
    for label, t in (("接手位置附近",prefix),("后续策略动作",max(prefix+50,(prefix+result["steps"])//2))):
        choice=min(set(files)-used,key=lambda i:(abs(t-i),i))
        used.add(choice)
        with np.load(files[choice],allow_pickle=False) as z:
            shots.append(figure(Image.fromarray(z["head"]),label,f"原策略实收图 · 第 {choice} 步"))
    with Image.open(source/"final.png") as img:
        shots.append(figure(img,"首试失败",f'原策略终局 · 第 {result["steps"]} 步'))
    status={"unstarted":"new","teacher_tried":"tried","native_success_pending_pack":"pack"}.get(
        audit["status"],"infra" if audit.get("queue_status")=="infrastructure_error" else "partial")
    issues=moves["endpoint_issues"]
    why="、".join(FAIL[k] for k in issues) or "终局真值待核"
    reason=ALARM.get(item["entry"]["reason"],item["entry"]["reason"])
    if item["entry"]["reason"]=="dropped_before_release":
        route="regrasp"
        next_check="先定位掉落物体，并核对重新抓取时哪只手可达。"
    elif issues==["grip"]:
        route="support"
        evidence=moves.get("release_evidence",{})
        heights=evidence.get("height_above_reset_mm",[])
        if heights and max(heights)>25:
            i=int(np.argmax(heights))
            next_check=f'末帧{("大块","中块","小块")[i]}比初始桌面支撑时高 {heights[i]/10:.1f} 厘米，需核实抓持、放稳后再松手。'
        else:
            next_check="先看是否仍握物，落稳后再执行松爪。"
    elif "order" not in issues:
        route="align"
        next_check="检查偏离行列的那一块，保留已放好的块，移动后重新核对间隔。"
    else:
        route="reorder"
        next_check="先核对目标槽和手中物体，判断可直接归位还是要先让位。"
    card=(f'<article id="{key}" data-fail="{" ".join(issues)}" data-how="{status}" data-route="{route}"><h2>{title}</h2>'
          f'<div class="type">首试末帧 · {why}　｜　{STATUS[status]}　｜　拟查 · {NEXT[route]}</div>'
          f'<p>第 {alarm} 步记录“{escape(reason)}”，接手候选为第 {prefix} 步。{next_check}</p>'
          f'<div class="frames">{"".join(shots)}</div></article>')
    return (branch,seed),title,key,card


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    items = read(args.round / "inputs.json")["items"]
    root=args.round.parents[1]
    moves=read(root/"size-recovery-moves.json")
    by_scene={r["scene"]:r for r in moves["admitted"]+moves["pending"]}
    audit={r["scene"]:r for r in read(root/"recovery-audit.json")["rounds"][args.round.name]["cases"]}
    cards, pending = [], []
    for item in items:
        if item["success"]:
            continue
        file = args.round.parent / "cases" / item["scene"] / "feedback.json"
        receipt=read(file) if file.exists() else {}
        evidence=by_scene[item["scene"]],audit[item["scene"]]
        if receipt.get("status") == "recovered":
            cards.append(panel(item,receipt,*evidence))
        else:
            pending.append(pending_panel(item,*evidence))
    priorities = list(NOTES)
    cards.sort(key=lambda c: (priorities.index(c[0]) if c[0] in priorities else len(priorities), c[0][1]))
    style = """*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#f4f5ef;color:#182e2b;font:16px/1.45 system-ui,sans-serif}main{max-width:1480px;margin:auto;padding:18px clamp(12px,3vw,44px) 52px}a{color:#006950}h1{font-size:clamp(23px,2.6vw,34px);margin:.35em 0}h2{font-size:21px;margin:0}p{margin:.45em 0 .8em}nav{display:flex;flex-wrap:wrap;gap:6px 12px;margin:14px 0}nav a{padding:4px 7px;background:white;border:1px solid #c4d4c9;border-radius:4px;font-size:14px;text-decoration:none}article{background:white;border:1px solid #d2dcd3;border-radius:9px;padding:15px 16px;margin:15px 0;scroll-margin-top:8px}.frames{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px}figure{margin:0}img{display:block;width:100%;height:auto;border-radius:5px}figcaption{margin-top:6px}small,.counts{display:block;color:#52685c;font-size:13px}.counts{margin-top:10px}footer{text-align:right}@media(max-width:760px){.frames{grid-template-columns:repeat(2,minmax(0,1fr))}article{padding:10px}}"""
    now = datetime.now().astimezone().strftime("%m-%d %H:%M")
    total = sum(not i["success"] for i in items)
    style += ".type{color:#075e52;font-size:14px;margin:.25em 0}.controls{display:flex;align-items:center;flex-wrap:wrap;gap:8px 14px}.controls select,button{font:inherit;padding:3px 5px}.counts{margin-bottom:2px}.pagebar{margin:10px 0}.pagebar span{margin:0 10px}article[hidden]{display:none}nav strong{padding:4px}"
    script = """const cards=Array.from(document.querySelectorAll('article')),fail=document.getElementById('fail'),how=document.getElementById('how'),route=document.getElementById('route'),jump=document.getElementById('jump'),previous=document.getElementById('previous'),next=document.getElementById('next'),n=4;
let page=0,visible=[];
function draw(){visible=cards.filter(a=>(!fail.value||a.dataset.fail.split(' ').includes(fail.value))&&(!how.value||a.dataset.how.split(' ').includes(how.value))&&(!route||!route.value||a.dataset.route===route.value));page=Math.min(Math.max(0,page),Math.max(0,Math.ceil(visible.length/n)-1));cards.forEach(a=>a.hidden=true);visible.slice(page*n,(page+1)*n).forEach(a=>a.hidden=false);previous.disabled=page===0;next.disabled=(page+1)*n>=visible.length;document.getElementById('count').textContent=visible.length?'第 '+(page+1)+' / '+Math.ceil(visible.length/n)+' 页 · '+visible.length+' 条':'没有符合条件的轨迹';}
function fromHash(){const id=decodeURIComponent(location.hash.slice(1)),found=cards.find(a=>a.id===id);if(!found)return;fail.value='';how.value='';if(route)route.value='';page=Math.floor(cards.indexOf(found)/n);draw();jump.value=id;found.scrollIntoView();}
for(const el of [fail,how,route].filter(Boolean))el.onchange=()=>{page=0;jump.value='';history.replaceState(null,'',location.pathname+location.search);draw();};
for(const [el,d] of [[previous,-1],[next,1]])el.onclick=()=>{page+=d;jump.value='';history.replaceState(null,'',location.pathname+location.search);draw();document.getElementById('filters').scrollIntoView();};
jump.onchange=()=>{if(jump.value)location.hash=jump.value;};window.addEventListener('hashchange',fromHash);draw();fromHash();"""
    def options(values):
        return "".join(f'<option value="{escape(k)}">{escape(v)}</option>' for k,v in values.items())
    dest_pending=args.output.with_name("size-recovery-pending.html")
    for section, entries, path, methods in (("已恢复",cards,args.output,METHOD),("待恢复",pending,dest_pending,STATUS)):
        is_finished=section=="已恢复"
        def tab(label,here,url):
            return f'<strong>{label}</strong>' if here else f'<a href="{url}">{label}</a>'
        tabs=(tab(f"已恢复 {len(cards)}",is_finished,args.output.name)+tab(f"待恢复 {len(pending)}",not is_finished,dest_pending.name))
        hint=("每行依次为首试失败、回到真实介入帧、教师纠正、通过判定前的最后一帧。" if is_finished
              else "每行是同一次首试的四帧。现场返回的原始失败仅用于诊断，成功恢复后才进入训练池。")
        second="恢复动作" if is_finished else "处理进度"
        select_jump=options({c[2]:c[1] for c in entries})
        route_select=("" if is_finished else '<label>拟查动作 <select id="route"><option value="">全部</option>'+options(NEXT)+'</select></label>')
        page=(f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" '
              f'content="width=device-width,initial-scale=1"><title>排列积木 · {section}</title><style>{style}</style>'
              f'<main id="top"><a href="size-monitor-live-1207.html#teacher-review">返回尺寸排序实验</a>'
              f'<h1>排列积木 · 失败与恢复</h1><nav aria-label="恢复进度">{tabs}</nav>'
              f'<p>基座 {total} 条真实失败。{hint}　{now} 更新</p><div class="controls" id="filters">'
              f'<label>首试表现 <select id="fail"><option value="">全部</option>{options(FAIL)}</select></label>'
              f'<label>{second} <select id="how"><option value="">全部</option>{options(methods)}</select></label>{route_select}'
              f'<label>跳到轨迹 <select id="jump"><option value="">选择种子</option>{select_jump}</select></label></div>'
              f'<div class="pagebar"><button id="previous">上一页</button><span aria-live="polite" id="count"></span>'
              f'<button id="next">下一页</button></div>'+"".join(c[3] for c in entries)+
              f'<footer><a href="#top">回到目录</a></footer></main><script>{script}</script></html>')
        temp=path.with_suffix(".partial")
        temp.write_text(page,encoding="utf-8")
        temp.replace(path)
    print(json.dumps({"recovered":len(cards),"pending":len(pending),"recovered_branches":dict(Counter(c[0][0] for c in cards)),
                      "frames":4*total, "bytes":[p.stat().st_size for p in (args.output,dest_pending)]}))


if __name__ == "__main__":
    main()
