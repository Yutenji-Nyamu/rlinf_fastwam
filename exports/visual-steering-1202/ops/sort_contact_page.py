"""Local keyframes come from the actual model inputs, not interpolation or a new inference run."""
from pathlib import Path
import json,sys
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
    rows=sorted(stats["rows"],key=lambda r:({154:0,57:1,11:2,138:3}.get(r["seed"],4),r["seed"]))
    for r in rows:
        s=r["seed"];left,right=g[s]
        assert left['win'] and not right['win']
        start=r['route_start']
        event=r['tilted'] or r['two_fingers']
        end=r['reference_lift']
        result="未转过 90°" if not r["tilted"] else "先前阶段已翻倒" if event<=start else "当前阶段或之后翻倒"
        title=("第 %s 步倾角首次达到 90°"%event) if r["tilted"] else "最高只转了 %.1f°"%r["peak_tilt_deg"]
        touch=f'首次双指接触在第 {r["two_fingers"]} 步，最长连续 {r["max_pinch"]} 步' if r["two_fingers"] else "记录中没出现两指同时接触目标"
        name=blocks[r["block"]]
        images="".join([photo(left,end,True,'槽 1 · 抬起前'),photo(left,end,False,'槽 1 · 抬起后'),
                  photo(right,event,True,'槽 1＋2 · 事件前'),photo(right,event,False,'槽 1＋2 · 事件后')])
        cards.append(f'<section id="s{s}" data-b="{r["block"]}" data-c="{result}"><header><b>种子 {s}　{name}</b><span>{result}</span></header><p>槽 1 在第 {end} 步抬起{name}。槽 1＋2 在完成 {start} 步时启用{name}提示，中心最高升了 {r["peak_center_mm"]:.1f} 毫米。{title}。{touch}。</p><div class="grid">{images}</div></section>')
    assert len(cards)==24
    head="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>排序 · 24 局未抬起</title>
<style>body{background:#f2f5f4;color:#102f3b;margin:24px auto;padding:0 16px;max-width:1320px;font:16px/1.65 system-ui}h1{font-size:26px;margin:0}p{margin:6px 0 14px}section{background:white;padding:18px 22px;border-radius:14px;box-shadow:0 1px 4px #1847530d;margin:16px 0;scroll-margin-top:65px}b{font-size:19px}span{color:#9f412c}header{display:flex;justify-content:space-between}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}figure{text-align:center;margin:0;font-size:14px}figure:nth-child(-n+2){color:#136949}img{width:100%;border-radius:5px}nav{padding:10px;background:#f2f5f4;position:sticky;top:0}select{border:1px solid #92aca9;border-radius:7px;background:white;padding:7px 12px;font-size:15px}@media(max-width:850px){.grid{grid-template-columns:repeat(2,1fr)}} </style>
<h1>同一初景，为什么没有提起来</h1>
<p>24 局中，槽 1 都成功，叠加槽 2 后至少一块的中心没比开局高出 25 毫米。按小、中、大顺序看第一块未抬起的积木，19 局翻转至少 90°，其中 3 局在轮到它之前已经翻倒。25 毫米只用于分析。</p>
<p>图取自策略实际收到的画面和终局。左两张夹着槽 1 首次抬起的时刻，右两张夹着翻转或首次双指接触的时刻。数值来自逐动作记录和同动作仿真重放。两侧各按自己的事件取图，步号可以不同。</p>
<nav><select id="b"><option value="">全部积木</option><option value="L">大块</option><option value="M">中块</option><option value="S">小块</option></select> <select id="c"><option value="">全部情况</option><option>先前阶段已翻倒</option><option>当前阶段或之后翻倒</option><option>未转过 90°</option></select>　<label id="n">24 局</label></nav>"""
    js="""<script>document.onchange=()=>{let n=0;for(const s of document.querySelectorAll('section')){const b=document.getElementById('b').value,c=document.getElementById('c').value;s.hidden=!!((b&&s.dataset.b!==b)||(c&&s.dataset.c!==c));if(!s.hidden)n++}document.getElementById('n').textContent=n+' 局'}</script></html>"""
    Path(out).write_text(head+"".join(cards)+js,encoding="utf8")
if __name__=="__main__":render(*sys.argv[1:])
