"""Build the standalone GAR walkthrough. Input: {step: base64 RGB JPEG} from official episode 0."""
import json, sys
from pathlib import Path
import numpy as np
from label114 import labels, draw_mask
from nested import CHANNELS

base = Path(__file__).resolve().parent
def read(name):
    return json.loads((base / name).read_bytes())


def windows():
    spans = read('label114.json')['events'][0]['spans']
    steps = sorted((t, role, k) for k, group in enumerate(labels(spans)) for t, role in group)
    assert spans['across'][1]==231
    groups = []
    for start in (14, 101, 201, 221):
        masks = [draw_mask(spans, np.array([start-1]), k)[0] for k in range(5)]
        rows = []
        for t, role, ch in steps:
            if start <= t < start + 50:
                order = next(k for k, m in enumerate(masks) if m[t-start, CHANNELS[ch]].all())
                rows.append([t, role, order])
        groups.append(dict(start=start, rows=rows, sizes=[int(m.sum()) for m in masks]))
    return groups


if __name__ == '__main__':
    root = Path(sys.argv[1])
    times = (202, 231, 249)
    if root.is_dir():
        import pyarrow.parquet as pq
        import base64, io
        from PIL import Image
        key = 'observation.images.cam_high'
        rows = pq.read_table(root/'data/chunk-000/episode_000000.parquet',columns=[key],use_threads=False)[key]
        required = {}
        for t in times:
            r = rows[t].as_py()
            im = Image.open(io.BytesIO(r['bytes']) if r.get('bytes') else root/r['path']).convert('RGB')
            im.thumbnail((384,288),Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf,'JPEG',quality=84,optimize=True)
            required[str(t)] = base64.b64encode(buf.getvalue()).decode()
    else:
        images = json.loads(root.read_bytes())
        if isinstance(images, list):
            images = images[0]['examples']
        required = {str(t): images[str(t)] for t in times}
    payload = json.dumps(dict(w=windows(), photos=required, mixes=read('curriculum116.json')['expected_per_pass']), separators=(',',':'))
    template = r'''<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>GAR · 一条魔方示教，怎样变成训练样本</title>
<style>
:root{color-scheme:light dark;--paper:light-dark(#faf9f5,#121c20);--ink:light-dark(#152d36,#edf2f1);--low:light-dark(#53656e,#b3c2c7);--card:light-dark(#fff,#1a292f);--line:light-dark(#dce1de,#3a4a4e);--c:light-dark(#086558,#6bd7c7);--amber:light-dark(#8f5316,#f0b461);--thin:color-mix(in srgb,var(--c) 9%,var(--card))}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}main{max-width:994px;margin:auto;padding:26px 22px 40px}h1,h2,p,figure{margin:0}h1{font-size:clamp(23px,3.3vw,32px);letter-spacing:-.035em;line-height:1.25;margin:6px 0 12px}h2{font-size:20px;line-height:1.4}small,.sub{color:var(--low);font-size:13px}header>small{font-weight:700;color:var(--c);letter-spacing:.08em}
section{padding:18px 0;border-top:1px solid var(--line);margin-top:18px}section+section{margin:0}.row,.flex{display:flex;gap:8px;align-items:center;flex-wrap:wrap}.row{justify-content:space-between;gap:12px;margin-bottom:10px}button,select{font:inherit;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:6px 12px;color:var(--ink)}button[aria-pressed=true]{background:var(--c);color:var(--card);border-color:var(--c);font-weight:600}button:hover{border-color:var(--c)}.rail{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}img{width:100%;display:block;aspect-ratio:4/3;object-fit:contain;border-radius:9px}figcaption{font-size:14px;margin-top:5px}figure b{color:var(--c)}#mid b{color:var(--amber)}.sub{margin:8px 0}.answer{background:var(--thin);padding:12px 15px;border-radius:9px;color:var(--c);font-weight:550;margin:12px 0 0}
.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-top:12px}.cards div{padding:10px 12px;border-radius:9px;background:var(--card);border:1px solid var(--line)}.cards div.given{background:var(--thin);border-color:var(--c)}.cards strong,.cards span{display:block}.cards span{color:var(--low);font-size:13px}.cards div.given span{color:var(--c);font-weight:bold}.timeline{display:flex;height:12px;background:var(--line);border-radius:5px;position:relative;margin:18px 1px 4px}.range{position:absolute;height:100%;background:var(--c);border-radius:3px}.mark{position:absolute;height:20px;background:var(--ink);width:2px;top:-4px}.scale{display:flex;justify-content:space-between;font-size:12px;color:var(--low)}.dist{display:flex;gap:2px;align-items:stretch;height:17px;overflow:hidden;border-radius:4px;margin-top:14px}.dist div{background:var(--c)}.nums{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:6px;margin:10px 0}.nums>div{display:grid;grid-template-columns:9px auto;column-gap:6px;align-items:center}.nums i{height:9px;border-radius:2px}.nums b{grid-column:2}.nums span{font-size:13px;color:var(--low)}
@media(max-width:670px){main{padding:17px 13px}.cards{grid-template-columns:1fr 1fr}.rail{gap:6px}.flex{gap:5px}figcaption{font-size:12px}figcaption b{display:block}button,select{padding:5px 9px;min-height:44px;font-size:14px}.nums>div{grid-template-columns:6px auto;column-gap:3px;font-size:12px}.nums i{height:6px}.nums span{font-size:12px}h2{font-size:17px}.sub{line-height:1.6}.row{gap:8px}}@media(max-width:369px){.cards{grid-template-columns:1fr}.nums{gap:2px}.nums b{grid-column:1/-1}}
</style>
<main>
<header><small>GAR　／　ROBOTWIN　　官方示教 00 · 272 步</small>
<h1>少给一个目标，手臂还要横移吗？</h1>
<p>要。专家的全部动作都保留。变化只在于上游是否指定横移结束时的姿态。</p></header>
<section>
<div class="row"><h2>整局里，省掉了哪一个点？</h2><div class="flex" id="compare"><button type="button">原候选 · 8 个姿态</button><button type="button">训练版 · 7 个姿态</button></div></div>
<div class="rail"><figure><img id="a" alt="抬起魔方"><figcaption><b>202 步</b> 抬起</figcaption></figure>
<figure id="mid"><img id="b" alt="横移结束"><figcaption><b>231 步</b> <span id="middle"></span></figcaption></figure>
<figure><img id="c" alt="到放置位置"><figcaption><b>249 步</b> 放置到位</figcaption></figure></div>
<p class="answer" id="compareText" aria-live="polite"></p>
<p class="sub">上面三张都是原始示教的真实画面。34 局成绩来自相同初景的几何插值回放。另有一套现场函数先抬再开柜，需要单独避柜。它的 8 个目标与这里的 8 点候选含义不同。</p>
</section>
<section>
<div class="row"><h2>从 13 个标记中截出 50 步</h2><div class="flex" id="pick"><button>抓物</button><button>握把</button><button>搬运</button><button>松手</button></div></div>
<p>训练版共 7 个手臂姿态，另有 3 次夹爪动作各记起止。竖线表示这 13 个标记，色带是当前窗口。</p>
<div class="timeline" id="line" aria-hidden="true"><span id="range" class="range"></span></div><div class="scale"><span>1 步</span><span id="where"></span><span>272 步</span></div>
<div class="flex" style="margin-top:10px"><label>请求点数</label><div class="flex" id="budget"><button>0</button><button>1</button><button>2</button><button>3</button><button>4</button></div></div>
<div class="cards" id="cards"></div><p class="answer" aria-live="polite" id="result"></p>
</section>
<section>
<div class="row"><h2>全体 50 条示教，实际给几个点？</h2><select aria-label="后半段训练方案" id="mix">
<option value="free10">建议 · 10% 留空，逐级乘 0.55</option><option value="free20">20% 留空，逐级乘 0.55</option><option value="free30">30% 留空，逐级乘 0.55</option><option value="uniform10">10% 留空，1–4 点等概率</option><option value="progressive10">10% 留空，上限从 1 升到 4</option></select></div>
<p class="sub">先用一半步数做纯抽屉训练，再选择后半段的方案。下图按全部 13,460 个窗口计算后半段的期望占比。</p>
<div class="dist" id="dist" aria-hidden="true"></div><div class="nums" id="nums"></div>
<p class="answer" aria-live="polite" id="clean"></p>
<p class="sub">有 314 个窗口本来就没有标记。两段各占一半是训练提案。图中比例均按起点等概率推算。</p>
</section></main>
<script>
const data=/*INPUT*/null
const el=id=>document.getElementById(id)
const names={approach:'左臂到上方',pick:'左臂抓取位',front:'右臂到把手前',align:'右臂握把位',lift:'左臂抬起',place:'左臂放置位',close_start:'左爪仍张开',close_end:'左爪闭合',grab_start:'右爪仍张开',grab_end:'右爪夹紧',release_start:'左爪仍夹紧',release_end:'左爪松开',pull:'右臂拉开'}
function group(id,initial,update){
 const arr=[...el(id).querySelectorAll('button')]
 function choose(n){arr.forEach((b,i)=>b.setAttribute('aria-pressed',String(i===n)));update(n)}
 arr.forEach((b,i)=>b.onclick=()=>choose(i));choose(initial)
}
;['a','b','c'].forEach((id,i)=>el(id).src='data:image/jpeg;base64,'+data.photos[[202,231,249][i]])
group('compare',1,i=>{
 el('middle').textContent=i?'横移交给模型补':'指定横移终点'
 el('compareText').textContent=i?'7 点 · 抬起后直接朝放置位插值，省去 231 步的指定姿态及停顿。回放成功 34/34。':'8 点 · 先横移、停顿，再下降。每个阶段都指定终点。回放成功 32/34。'
})
let k=2,idx=1
const all=[...new Set([...data.w.flatMap(w=>w.rows.map(r=>r[0])),183])]
for(const t of all){const m=document.createElement('span');m.className='mark';m.style.left=((t-1)/272*100)+'%';el('line').appendChild(m)}
function update(){
 const w=data.w[idx],n=w.rows.length
 el('range').style.left=(w.start-1)/272*100+'%';el('range').style.width=50/272*100+'%'
 el('where').textContent='第 '+w.start+'–'+(w.start+49)+' 步 · 可给 '+n+' 点'
 el('cards').innerHTML=w.rows.map(([t,name,rank])=>'<div class="'+(k>=rank?'given':'')+'"><strong>'+t+' · '+names[name]+'</strong><span>'+(k>=rank?'给定 '+(name.includes('_')?1:6)+' 个值':'模型补全')+'</span></div>').join('')
 el('result').textContent='请求 '+k+' 点，实际给 '+Math.min(k,n)+' 点。700 个控制值中给定 '+w.sizes[k]+' 个，模型补 '+(700-w.sizes[k])+' 个。'
}
group('pick',1,i=>{idx=i;update()})
group('budget',2,i=>{k=i;update()})
function mix(){
 const p=data.mixes[el('mix').value].actual_pct
 const palette=['var(--low)','var(--c)','color-mix(in srgb,var(--c) 61%,var(--card))','var(--amber)','var(--ink)']
 el('dist').innerHTML=p.map((v,i)=>'<div style="background:'+palette[i]+';flex:'+v+'"></div>').join('')
 el('nums').innerHTML=p.map((v,i)=>'<div><i style="background:'+palette[i]+'"></i><span>'+i+' 点</span><b>'+v.toFixed(2)+'%</b></div>').join('')
 el('clean').textContent='后半段无引导 '+p[0].toFixed(2)+'%，1–2 点 '+(p[1]+p[2]).toFixed(2)+'%。合并前后两段，整次训练约 '+(50+p[0]/2).toFixed(2)+'% 无引导。'
}
el('mix').onchange=mix;mix()
</script></html>'''
    (base/'walk116.html').write_text(template.replace('/*INPUT*/null',payload),encoding='utf8')
