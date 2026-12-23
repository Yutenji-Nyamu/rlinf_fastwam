"""Offline viewer. Run after compare153.py or on the four published small files."""
from pathlib import Path
import json,sys,csv
source=Path(__file__).resolve().parent
def load(n):return json.loads((source/(n+'153.json')).read_bytes())
with (source/'by_seed153.csv').open(encoding='utf8') as f:
    it=csv.reader(f); headers=next(it); rows=[[int(x)for x in r[:13]]+[r[13],float(r[14])] for r in it]
data=dict(report=load('stats'),loss=load('loss'),ctrl=load('cause'),headers=headers,rows=rows)
assert len(rows)==data['report']['matched']==158 and data['report']['checkpoint']==44000
doc=r'''<!doctype html><html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>GAR 风格实验 · 训练与 44k 同初景对照</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f6f6;color:#163341;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}main{width:min(1160px,95%);margin:24px auto 66px}h1,h2,h3,p{margin:0}h1{font-size:clamp(23px,3vw,33px);letter-spacing:-.03em;line-height:1.38}h2{font-size:20px}h3{font-size:16px}b{color:#057568}small,.hint{color:#536b77;font-size:13px}header,nav,.flex,.controls{display:flex;gap:8px;align-items:center;flex-wrap:wrap}header,.flex{justify-content:space-between}header{padding:12px 2px 4px}nav{margin-top:8px}a{font-weight:600;color:#17685f;text-decoration:none}a:hover{text-decoration:underline}
section{background:white;border:1px solid #d6e0e2;padding:20px 23px;margin-top:16px;border-radius:13px;scroll-margin-top:10px}
.metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:14px 0}article{padding:12px 17px;background:#e4efee;border-radius:9px}article strong{display:block;font-size:24px;letter-spacing:-.04em}article:last-child{background:#f9ebe1}
button,select,input{font:inherit;color:inherit;border:1px solid #ccdadc;background:white;padding:5px 11px;border-radius:7px}button,select{cursor:pointer}button[aria-pressed=true]{background:#155751;color:white;border-color:#155751}input{width:135px}#plot{width:100%;display:block;cursor:crosshair;touch-action:pan-y;min-width:570px}svg text{fill:#506875;font-size:13px}#reading{font-weight:650;color:#15645f}.hint{margin-top:7px}.sc{overflow:auto;margin-top:9px}.cols{display:grid;grid-template-columns:3fr 2fr;gap:26px;align-items:center}.cols>*{min-width:0}
table{border-collapse:separate;border-spacing:0;white-space:nowrap;width:100%;font-size:14px}tr:hover{background:#edf5f8}td,th{text-align:right;border-bottom:1px solid #e3ebed;padding:6px 11px}th{background:#f0f5f6;color:#455d68;font-weight:600;position:sticky;top:0;z-index:1}td:first-child,th:first-child{text-align:left}td:first-child{font-weight:650}.alert,.bad{background:#ffede1;color:#a94319}.good{color:#046b63}#details .sc{max-height:535px}#details th:first-child,#details td:first-child{position:sticky;left:0;background:#ecf3f4}#details th:first-child{z-index:2}#details td{padding:7px 8px}summary{font-weight:650;cursor:pointer;color:#186d65}details{margin-top:10px}p{margin-top:9px}
@media(max-width:960px){.cols{display:block}.metrics{grid-template-columns:1fr 1fr}.metrics article{padding:9px}.metrics strong{font-size:21px}section{padding:13px}.sc{margin-bottom:7px}.controls{font-size:13px}.hint{margin:8px 0}}
</style><main>
<header><div><small>GAR　/　抽屉任务　/　2026.12.23　11:56:40 北京时间</small><h1>训练完成，风格怎样改变了动作？</h1></div><nav><a href="#curve">训练</a> · <a href="#styles">风格</a> · <a href="#probe">物理对照</a> · <a href="#details">逐局</a></nav></header>
<p>训练覆盖全部 50,000 步。评测取 44k 权重已经跑完 11 档的 <b>158 个共同初景</b>，每档最终目标为 192 局。</p>
<div class="metrics"><article>最后 500 步 loss<strong>0.000317</strong><small>100 次存档中最低</small></article><article>快速 · CFG 1<strong>少 53 步</strong><small>152 对共同成功，按初景相减</small></article><article>高抬 · CFG 1.5<strong>高 9.29 cm</strong><small>与原速配对，物品持续高度</small></article><article>快速 · CFG 2<strong>128 / 158</strong><small>比 CFG 1 少成功 27 局</small></article></div>
<section id="curve"><div class="flex"><h2>训练损失</h2><div class="controls"><button data-b="0">全程</button><button data-b="40000">最后 1 万步</button><button data-b="45000">最后 5 千步</button></div></div>
<div class="cols"><div><div class="sc"><svg role="img" aria-label="训练 loss 曲线，方向键选择存档" tabindex="0" id="plot" viewBox="0 0 1000 238"></svg></div><div class="flex"><span id="reading"></span><small id="scale"></small></div></div>
<div><h3>同长度的相邻窗口</h3><div class="sc"><table><thead><tr><th>窗口</th><th>前一段</th><th>最后一段</th><th>变化</th></tr></thead><tbody id="tails"></tbody></table></div></div></div>
<p class="hint">每 500 步一个点。悬停或按左右键读数。50k 同时是末步和最低损失，另取 44k 与 45k。此处是训练损失，闭环成绩见下表。</p></section>
<section id="styles"><h2>同一批初景，三种新风格</h2><p>CFG 1 只用带风格的预测。更大的系数放大它与无风格预测的差。原速也带有明确的 normal 标签。</p>
<div class="sc"><table><thead><tr><th>风格</th><th>CFG</th><th>成功</th><th>成功步数</th><th>配对步差</th><th>近物步差</th><th>握把步差</th><th>高度差 cm</th><th>救回 / 新增失败</th></tr></thead><tbody id="groups"></tbody></table></div>
<p class="hint">步数取成功局中位数。差值只看同初景两边成功且数据齐全的轨迹，减去原速后再取中位数。近物与握把分别看左右手首次闭合前连续在 10 厘米内的步数。高度取每局物品相对起点的第十高值。</p></section>
<section id="probe"><h2>快速档为什么会撞飞物品？</h2><p>选出 16 局 CFG 2 失败、前 50 步物品横移超过 6 cm 的现场。恢复初景，固定同一份首段输入，分别回放不同动作。只换回 CFG 1 的左臂六关节，越界从 <b>16 局降到 0 局</b>。只换夹爪，仍有 15 局越界。</p>
<details><summary>查看每局前 50 步最大横移量（毫米）</summary><div class="sc"><table><thead><tr><th>初景</th><th>1</th><th>1.5</th><th>1.75 插值</th><th>2</th><th>2 换左臂</th><th>2 换左爪</th></tr></thead><tbody id="causes"></tbody></table></div><p class="hint">此表使用首段原始提案连续执行，1.75 为动作插值。正式评测中途可以重新观察。下表使用实际下发动作，横移量可能不同。极端值包含仿真里物品被弹飞后的运动。</p></details></section>
<section id="details"><div class="flex"><h2>逐局查找</h2><div class="controls"><select id="filter" aria-label="类别"><option value="all">全部初景</option><option value="ctrl">16 局物理对照</option><option value="swap">原速与快速 1 成败互换</option><option value="lost">原速成功、快速 2 失败</option><option value="teacher">提供过风格示范</option><option value="new">没有风格示范</option></select><input id="pick" placeholder="初景编号" aria-label="初景编号"><b id="n"></b></div></div>
<div class="hint">数字为完成步数。* 标识有对应风格示范的 34 个初景。最右列为快速 CFG 2 正式执行时物品的最大水平位移。</div>
<div class="sc"><table><thead><tr id="columns"></tr></thead><tbody id="cases"></tbody></table></div></section>
</main><script>const D=__DATA__;

const $=id=>document.getElementById(id), vals=Object.entries(D.loss.checkpoints).map(([x,y])=>[+x,+y]).sort((a,b)=>a[0]-b[0]);
let series,at;
const svg=$('plot');
function highlight(j){
 at=Math.max(0,Math.min(series.length-1,j));let [s,y,x,h]=series[at];
 $('focus').innerHTML=`<line x1="${x}" x2="${x}" y1="12" y2="199" stroke="#417481" stroke-dasharray="4 4"/><circle cx="${x}" cy="${h}" r="5" fill="#174957" stroke="white" stroke-width="2"/>`;
 $('reading').textContent=`第 ${s.toLocaleString()} 步　最近 500 步均值 ${y.toFixed(8)}`;
}
function draw(begin){
 const all=begin===0;
 let a=vals.filter(x=>x[0]>begin), y=a.map(x=>x[1]),scale=t=>all?Math.log10(t):t;
 let lo=scale(Math.min(...y)),hi=scale(Math.max(...y)),pad=(hi-lo)*.065, f=(s)=>105+(s-begin)/(50000-begin)*862,g=v=>198-182*(v-lo+pad)/(hi-lo+2*pad);
 let out='';
 for(let j=0;j<=4;j++){
   const raw=lo+(hi-lo)*j/4,h=g(raw);
   out+=`<path d="M105 ${h}H967" stroke="#dbe5e8"/><text x="94" y="${h+4}" text-anchor="end">${(all?10**raw:raw).toFixed(6)}</text>`;
 }
 for(let j=0;j<=5;j++){
   let n=begin+(50000-begin)*j/5;
   out+=`<text x="${f(n)}" y="221" text-anchor="middle">${n/1000}k</text>`;
 }
 series=a.map(([s,t])=>[s,t,f(s),g(scale(t))]);
 out+=`<polyline stroke="#087e78" stroke-width="2.6" fill="none" points="${series.map(p=>p.slice(2).join(',')).join(' ')}"/>`;
 for(const [s,y,x,h] of series)if([44000,45000,50000].includes(s)){
   out+=`<circle cx="${x}" cy="${h}" r="4.3" fill="#cd6528" stroke="white" stroke-width="1.2"><title>${s/1000}k · ${y.toFixed(8)}</title></circle>`;
 }
 svg.innerHTML=out+'<g id="focus"></g>';highlight(series.length-1);
 $('scale').textContent=(all?'全程 · 对数纵轴':'尾段 · 线性纵轴')+'　橙色为评测权重';
 document.querySelectorAll('[data-b]').forEach(n=>n.setAttribute('aria-pressed',+n.dataset.b===begin))
}
svg.onpointermove=svg.onpointerdown=ev=>{let x=(ev.clientX-svg.getBoundingClientRect().left)*1000/svg.getBoundingClientRect().width;highlight(Math.round((x-105)/862*series.length)-1)};
svg.onkeydown=e=>{if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();highlight(at+(e.key==='ArrowLeft'?-1:1))}}
for(let el of document.querySelectorAll('[data-b]'))el.onclick=()=>draw(+el.dataset.b);
draw(0);
$('tails').innerHTML=D.loss.tails.map(([n,a,b,d])=>`<tr><td>${n.toLocaleString()}</td><td>${a.toFixed(7)}</td><td>${b.toFixed(7)}</td><td class="good">${d.toFixed(2)}%</td></tr>`).join('');
const names=['原速','快速','小心','高抬','不写风格','快速','小心','高抬','快速','小心','高抬'], cfg=[1,1,1,1,0,1.5,1.5,1.5,2,2,2],keys=D.headers.slice(2,13);
const signed=v=>+(v.toFixed(2))>0?'+'+Number(v.toFixed(2)):Number(v.toFixed(2)).toString();
const order=[0,4,1,5,8,2,6,9,3,7,10];
$('groups').innerHTML=order.map(i=>{
 const a=D.report.groups[keys[i]],d=a.diff;
 return `<tr ${i==8?'class="alert"':''}><td>${names[i]}</td><td>${cfg[i]}</td><td>${a.n}/158</td><td>${a.steps}</td><td>${signed(d.steps.median)}</td><td>${signed(d.pick_near.median)}</td><td>${signed(d.handle_near.median)}</td><td>${signed(d.sustained_mm.median/10)}</td><td>${a.both['01']||0} / ${a.both['10']||0}</td></tr>`
}).join('');
let ctrl=Object.fromEntries(D.ctrl.map(x=>[x.seed,x]));
$('columns').innerHTML='<th>初景</th>'+order.map(i=>`<th>${names[i]}<br>${cfg[i]}</th>`).join('')+'<th>前 50 步<br>横移 mm</th>';
function cases(){
 const txt=$('pick').value.trim(),f=$('filter').value;
 const a=D.rows.filter(r=>String(r[0]).includes(txt)&&(f==='all'||f==='ctrl'&&ctrl[r[0]]||f==='new'&&!r[1]||f==='lost'&&r[2]>0&&r[10]<0||f==='swap'&&r[2]*r[3]<0||f==='teacher'&&r[1]));
 $('n').textContent=a.length+' 条';
 $('cases').innerHTML=a.map(r=>`<tr><td>${r[0]}${r[1]?' *':''}</td>${order.map(i=>`<td class="${r[2+i]>0?'':'bad'}">${r[2+i]>0?r[2+i]:'失败'}</td>`).join('')}<td>${r[14].toFixed(1)}</td></tr>`).join('');
}
$('pick').oninput=$('filter').onchange=cases;cases();
$('causes').innerHTML=D.ctrl.map(r=>`<tr><td>${r.seed}</td>${['w1','w15','w175','w2','arm1','jaw1'].map(k=>`<td class="${r[k].cross?'bad':''}">${r[k].max_mm.toFixed(1)}</td>`).join('')}</tr>`).join('');
</script></html>'''
dest=Path(sys.argv[1])
dest.parent.mkdir(exist_ok=True,parents=True)
dest.write_text(doc.replace('__DATA__',json.dumps(data,separators=(',',':'))),encoding='utf8')
print(dest.name,dest.stat().st_size)
