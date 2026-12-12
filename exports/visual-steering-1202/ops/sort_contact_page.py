"""Local keyframes come from the actual model inputs, not interpolation or a new inference run."""
from pathlib import Path
import json,sys


def failure(r):
    """First entry of this target to first tip inclusive. Count contact snapshots."""
    start,tip=r["route_start"],r["tilted"]
    if tip is not None and tip<=start:
        return "提前翻倒",f"翻倒比切入这个目标早 {start-tip} 步。先检查上一段是否碰到了旁边的块。"
    durations=[max(0,min(j,tip or r["actions"])-max(i,start+1)+1) for i,j in r["pinch_intervals"]]
    if tip is None:
        return "没翻倒也没抬起",f"中心水平最多移动 {r['horizontal_mm']/10:.1f} 厘米。需要把接触、夹紧和起抬分开看。"
    if sum(durations)<=1:
        return "还没夹住就翻倒",f"切入后过了 {tip-start} 步翻倒。切入至翻倒仅 {sum(durations)} 步看到两指同时接触。"
    return "双指接触后翻倒",f"切入后过了 {tip-start} 步翻倒。期间最长连续 {max(durations)} 步双指接触，仍未成功提起。"


def line(r):
    events=[(r["route_start"],"提示启用"),(r["any_finger"],"首次碰到"),
            (r["two_fingers"],"首次双指接触"),(r["tilted"],"首次翻倒")]
    return "".join(f'<li><small>{name}</small><strong>第 {t} 步</strong></li>'
                   for t,name in sorted((t,n) for t,n in events if t is not None))


def render(source,report,out):
    gallery=json.loads(Path(source).read_bytes())
    if isinstance(gallery,dict): gallery=gallery["rows"]
    g={r['seed']:r['pair']for r in gallery}
    stats=json.loads(Path(report).read_bytes())
    blocks={"S":"小块","M":"中块","L":"大块"}
    cards=[]
    def photo(row,at,before,label):
        a=[x for x in row["frames"] if (x["t"]<=at if before else x["t"]>at)]
        p=a[-1] if before else a[0]
        return f'<figure><img alt="{label}" src="{p["src"]}"><figcaption>{label} · 第 {p["t"]} 步</figcaption></figure>'
    rows=sorted(stats["rows"],key=lambda r:({11:0,154:1,57:2,89:3}.get(r["seed"],4),r["seed"]))
    for r in rows:
        s=r["seed"];left,right=g[s]
        assert left['win'] and not right['win']
        start=r['route_start']
        event=r['tilted'] or r['two_fingers']
        end=r['reference_lift']
        result,detail=failure(r)
        name=blocks[r["block"]]
        images="".join([photo(left,end,True,'槽 1 · 抬起前'),photo(left,end,False,'槽 1 · 抬起后'),
                  photo(right,event,True,'槽 1＋2 · 事件前'),photo(right,event,False,'槽 1＋2 · 事件后')])
        cards.append(f'<section id="s{s}" data-b="{r["block"]}" data-c="{result}"><header><b>种子 {s}　{name}</b><span>{result}</span></header><p>槽 1 在第 {end} 步抬起{name}。加槽 2 后最高只升了 {r["peak_center_mm"]:.2f} 毫米。{detail}</p><ol aria-label="双槽事件顺序">{line(r)}</ol><div class="grid">{images}</div></section>')
    assert len(cards)==24
    head="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>排序 · 24 局未抬起</title>
<style>body{background:#f2f5f4;color:#102f3b;margin:24px auto;padding:0 16px;max-width:1320px;font:16px/1.65 system-ui}h1{font-size:26px;margin:0}p{margin:6px 0 14px}section{background:white;padding:18px 22px;border-radius:14px;box-shadow:0 1px 4px #1847530d;margin:16px 0;scroll-margin-top:65px}b{font-size:19px}span{color:#9f412c}header{display:flex;justify-content:space-between}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}figure{text-align:center;margin:0;font-size:14px}figure:nth-child(-n+2){color:#136949}img{width:100%;border-radius:5px}nav{padding:10px;background:#f2f5f4;position:sticky;top:0}select{border:1px solid #92aca9;border-radius:7px;background:white;padding:7px 12px;font-size:15px}@media(max-width:850px){.grid{grid-template-columns:repeat(2,1fr)}} </style>
<style>ol{display:flex;flex-wrap:wrap;padding:0;gap:6px;list-style:none}li{background:#edf4f5;border-radius:6px;padding:5px 12px}small{margin-right:9px;color:#405761}label{white-space:nowrap}nav{z-index:1}header span{font-weight:600}select{max-width:46%}@media(max-width:520px){nav{position:static}header{flex-wrap:wrap}body{padding:0 8px}section{padding:14px}ol{font-size:14px}li{padding:4px 6px}}</style>
<h1>同一初景，为什么没有提起来</h1>
<p>24 局中，槽 1 都成功，叠加槽 2 后至少一块的中心没比开局高出 25 毫米。按小、中、大顺序看第一块未抬起的积木，19 局翻转至少 90°，其中 3 局在轮到它之前已经翻倒。25 毫米只用于分析。</p>
<p>图取自策略实际收到的画面和终局。左两张夹着槽 1 首次抬起的时刻，右两张夹着翻转或首次双指接触的时刻。数值来自逐动作记录和同动作仿真重放。两侧各按自己的事件取图，步号可以不同。</p>
<p>按时间看下方双槽事件。3 局提前翻倒，9 局切入后到翻倒只见 0–1 步双指接触，7 局有连续双指接触仍翻倒，5 局始终没翻倒也没抬起。这里双指接触只代表两侧同时碰到物体。</p>
<nav><select aria-label="选择目标" id="b"><option value="">全部积木</option><option value="L">大块</option><option value="M">中块</option><option value="S">小块</option></select> <select aria-label="失败情况" id="c"><option value="">全部情况</option><option>提前翻倒</option><option>还没夹住就翻倒</option><option>双指接触后翻倒</option><option>没翻倒也没抬起</option></select>　<label id="n">24 局</label></nav>"""
    js="""<script>document.onchange=()=>{let n=0;for(const s of document.querySelectorAll('section')){const b=document.getElementById('b').value,c=document.getElementById('c').value;s.hidden=!!((b&&s.dataset.b!==b)||(c&&s.dataset.c!==c));if(!s.hidden)n++}document.getElementById('n').textContent=n+' 局'}</script></html>"""
    Path(out).write_text(head+"".join(cards)+js,encoding="utf8")
if __name__=="__main__":render(*sys.argv[1:])
