"""Build a single offline page from the camera samples and four teacher audits."""
import json,sys
from pathlib import Path
folder=Path(__file__).resolve().parent
photos=json.loads(Path(sys.argv[1]).read_bytes())
design=json.loads((folder/'design152.json').read_bytes())
for tag in ['normal','fast','careful','lift_high']:
    assert len(photos)==len(design[tag])==34
    for panel in design[tag]:
        row=photos[str(panel['seed'])][tag]
        assert row['n']==panel['steps']==len(row['z']) and len(row['marks'])==4
        row['stable']=panel['stable']
        row['zmid']=panel['transfer_mm']
        row['stages']=panel['stages']
html="""<!DOCTYPE html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>GAR 152 · 同景四种动作</title>
<style>
*{box-sizing:border-box}body{font:15px/1.5 system-ui,'Microsoft YaHei',sans-serif;color:#142d3b;margin:0 auto;padding:20px clamp(14px,3vw,45px);max-width:1510px;background:#f4f7f8;font-variant-numeric:tabular-nums}
header,nav,.line,.note,.form{display:flex;gap:10px;align-items:center;justify-content:space-between;flex-wrap:wrap}
h1,h2,p{margin:0}h1{font-size:24px;letter-spacing:.01em}h1 small{color:#536d76;font-weight:500;font-size:15px}
button,select{font:inherit;border:1px solid #b7c8cf;border-radius:6px;background:white;color:inherit;cursor:pointer;padding:6px 13px}
button:hover,button.on{background:#174c59;color:#fff;border-color:#174c59}
.form{gap:6px}p,.note{color:#526d78;font-size:13px}.note{margin:10px 0}
nav{margin:18px 0 12px}.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}
article,section{background:white;border:1px solid #d6e0e4;border-radius:8px;overflow:hidden}article{border-top:4px solid var(--c)}
.line{padding:9px 12px;gap:3px;font-size:13px}strong{font-size:17px;color:var(--c)}.delta{font-size:18px;font-weight:bold}img{display:block;width:100%;aspect-ratio:4/3;object-fit:contain;background:#f1f3f4}
section{padding:14px 18px;margin-top:14px}h2{font-size:16px}svg{display:block;width:100%;height:auto}text{font:12px system-ui;fill:#526d78}.sel{color:#b45912}
.chart{display:grid;grid-template-columns:1.7fr 1fr;gap:24px}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:right;border-bottom:1px solid #e5eaee;padding:6px 0}th:first-child,td:first-child{text-align:left}footer{color:#506874;font-size:13px;margin:13px 0}
@media(max-width:930px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}.chart{grid-template-columns:1fr;gap:0}h1 small{display:block}.form{gap:4px}button,select{padding:6px 9px}}
</style>
<header><h1>同一初景，四种动作　<small>GAR 152　/　教师示范 · 34 组</small></h1>
<div class="form"><button id="prev">← 上一组</button><select aria-label="选择初景" id="case"></select><button id="next">下一组 →</button></div></header>
<div class="note"><p id="text"></p><span>← → 切换初景</span></div>
<nav><div id="events" class="form"></div><p>按同一操作阶段对照，显示实际采集步号</p></nav>
<div class="grid" id="grid"></div>
<section class="chart"><div><div class="line"><h2>物品比起点高多少</h2><p>厘米 · 横轴为执行步，圆点对应画面</p></div><svg viewBox="0 0 710 225" id="plot"></svg></div>
<div><div class="line"><h2>各段用了几步</h2><p>双臂共用时间轴</p></div><table id="table"></table></div></section>
<footer>全组中位数　原速 261 步　·　快速 206 步　·　小心 297.5 步　·　高抬横移平均物高增加 9.55 cm。<br>原速画面取自官方数据，其他画面取自同初景物理重放。表格选列部分阶段。静置检验在首次成功后追加 200 个物理小步。此页展示训练示范，策略成绩另计。</footer>
<script>
const bank=DATA152, ids=Object.keys(bank).map(Number).sort((a,b)=>a-b), el=id=>document.getElementById(id)
const modes=['normal','fast','careful','lift_high'],names=['原速','快速','小心','高抬'], colors=['#42596b','#087a60','#a85513','#7250b3']
const events={pick:'下探抓取',align:'对准把手',across:'跨沿搬运',place:'放置下降'}
const initial=location.hash.slice(1).split('/')
let focus=events[initial[1]]?initial[1]:'across'
el('case').innerHTML=ids.map((s,i)=>'<option value="'+s+'">初景 '+s+'　'+(i+1)+'/34</option>').join('')
if(initial[0] && ids.includes(+initial[0]))el('case').value=initial[0]
el('events').innerHTML=Object.entries(events).map(([k,v])=>'<button data-event="'+k+'">'+v+'</button>').join('')
for(const b of el('events').children)b.onclick=()=>{focus=b.dataset.event;draw()}
function draw(){
 const id=el('case').value || '0', scene=bank[id], rows=modes.map(m=>scene[m])
 if(!scene)return
 el('text').textContent=scene.text
 history.replaceState(null,'','#'+id+'/'+focus)
 for(const b of el('events').children)b.classList.toggle('on',b.dataset.event===focus)
 el('grid').innerHTML=rows.map((r,i)=>{
   const shot=r.marks[focus], delta=['官方轨迹','少 '+(rows[0].n-r.n)+' 步','多 '+(r.n-rows[0].n)+' 步','高 '+((r.zmid-rows[0].zmid)/10).toFixed(1)+' cm'][i]
   return '<article style="--c:'+colors[i]+'"><div class="line"><strong>'+names[i]+' · '+modes[i]+'</strong><b class="delta">'+delta+'</b></div><img alt="'+names[i]+events[focus]+'" src="data:image/jpeg;base64,'+shot.pic+'"><div class="line"><span>第 '+shot.t+' 步 / '+r.n+' 步</span>'+(r.stable?'静置后成功':'<span class="sel">静置后未保持</span>')+'</div></article>'
 }).join('')
 const end=Math.ceil(Math.max(...rows.map(r=>r.n))/50)*50, top=Math.max(300,Math.ceil(Math.max(...rows.map(r=>Math.max(...r.z)))/100)*100), x=t=>40+645*t/end,y=h=>189-174*h/top
 let svg=''
 for(let h=0;h<=top;h+=100)svg+='<path d="M40 '+y(h)+'H685" stroke="#d3e0e3"/><text x="12" y="'+(y(h)+4)+'">'+h/10+'</text>'
 for(let t=0;t<=end;t+=50)svg+='<text x="'+x(t)+'" text-anchor="middle" y="216">'+t+'</text>'
 rows.forEach((r,i)=>{let pos=r.marks[focus].t;svg+='<polyline fill="none" stroke="'+colors[i]+'" stroke-width="2.5" points="'+r.z.map((h,t)=>x(t+1).toFixed(1)+','+y(h).toFixed(1)).join(' ')+'"/><circle cx="'+x(pos)+'" cy="'+y(r.z[pos-1])+'" r="5" stroke="#fff" stroke-width="1.5" fill="'+colors[i]+'"/>'})
 el('plot').innerHTML=svg
 el('table').innerHTML='<tr><th>阶段</th>'+names.map((n,i)=>'<th style="color:'+colors[i]+'">'+n+'</th>').join('')+'</tr>'+Object.entries({approach:'到物品上方',pick:'下探',front:'到把手前',align:'对准把手',pull:'拉柜',across:'横移',place:'放置下降'}).map(([k,n])=>'<tr'+(k===focus?' style="background:#eef6fa;font-weight:bold"':'')+'><td>'+n+'</td>'+rows.map(r=>'<td>'+r.stages[k]+'</td>').join('')+'</tr>').join('')
}
function move(k){el('case').selectedIndex=(el('case').selectedIndex+k+34)%34;draw()}
el('prev').onclick=()=>move(-1);el('next').onclick=()=>move(1);el('case').onchange=draw
document.onkeydown=e=>{if(e.target.tagName==='SELECT')return;if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();move(e.key==='ArrowLeft'?-1:1)}}
draw()
</script></html>"""
dest=Path(sys.argv[2])
dest.parent.mkdir(parents=True,exist_ok=True)
dest.write_text(html.replace('DATA152',json.dumps(photos,separators=(',',':')).replace('<',r'\u003c')),encoding='utf8')
print(dest,dest.stat().st_size)
