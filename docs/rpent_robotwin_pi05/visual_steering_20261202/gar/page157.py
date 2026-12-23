"""Create a local standalone, no external libraries. Input from example157.py."""
from pathlib import Path
import json,sys
data=json.loads(Path(sys.argv[1]).read_bytes())
page=r"""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>GAR · 一个起点学什么</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f6f8;color:#122d42;font:16px/1.65 "Microsoft Yahei",system-ui,sans-serif}
main{max-width:1060px;padding:22px;margin:auto}h1{font-size:28px;margin:0}h2{font-size:20px;margin:0 0 13px}p{margin:7px 0}
article{background:white;border:1px solid #d5e0e7;border-radius:14px;padding:19px;margin-top:16px}
.row{display:grid;grid-template-columns:265px auto;gap:22px;align-items:center}
img{width:100%;aspect-ratio:4/3;display:block;border-radius:8px;background:#e0eef0}
small{font-size:14px;color:#4b6376}b{font-weight:700}em{font-style:normal;color:#037865;font-weight:bold}
label{font-size:15px}input{width:100%;accent-color:#007d74;cursor:pointer;margin:12px 0}
svg{width:100%;display:block;font-size:14px;font-family:inherit}button{font:inherit;font-size:14px;cursor:pointer;border:1px solid #c0d2d7;border-radius:6px;background:white;color:inherit;padding:5px 12px;margin:3px 5px 3px 0}
button[aria-pressed=true]{background:#0c425a;color:white} .info{display:flex;align-items:center;justify-content:space-between;gap:12px}
@media(max-width:720px){.row{grid-template-columns:1fr;gap:7px}main{padding:12px}article{padding:13px}img{max-width:320px;margin:auto}.info{flex-wrap:wrap}}
</style><main>
<small>GAR　·　真实训练样本　 /　抽屉任务</small><h1>一张现场图，后面学哪些动作？</h1>
<article><h2>快速版第 0 局　·　222 步动作，40 个看图时刻</h2>
<div class="row"><div><img id="im" alt="快速版训练输入的主相机图"><small id="ic"></small></div><div>
<p id="cap"></p><svg id="timeline" viewBox="0 0 630 75"></svg>
<div class="info"><label for="t">拖动切换输入画面</label><small id="idx"></small></div>
<input id="t" type="range" min="0" max="39" value="1">
<div><button id="p">上一帧</button><button id="n">下一帧</button><button id="tail">看最后一帧</button></div>
<small>短线是保存的 40 个时刻。绿色是这张图对应的动作。相邻两张图可以学到许多相同的动作。</small></div></div></article>
<article><h2>281 号魔方　·　同一个现场，目标不同，走法也不同</h2>
<div class="row"><div><img id="fm" alt="三条路线共享的主相机图"><small id="fc"></small></div>
<div><div id="buttons"></div><p id="desc"></p>
<svg viewBox="0 0 630 183" id="plot"></svg>
<div class="info"><b style="color:#137768">低　71.0°</b><b style="color:#5245b0">中　82.7°</b><b style="color:#ae4d13">高　94.3°</b><button id="hide">试试隐藏目标</button></div>
<p id="why"></p></div></div>
<small>曲线显示左臂第三关节的真实控制指令。每个起点都共享同一张图、同一状态和任务文字。三条路线均完成任务并通过静置检查，图中只画将要学习的片段。</small>
</article><p><small>页面只展示主相机。模型训练还会读取两只腕相机和关节状态。页面中的两个窗口集来自独立的数据预览。</small></p></main>
<script>
const D=%%DATA%%,A=D.fast,B=D.follow,$=id=>document.getElementById(id)
function fast(){let i=+$('t').value,s=A.starts[i],end=Math.min(A.length,s+50),x=v=>22+v*586/A.length;
$('im').src=A.images[i];$('ic').textContent='已执行 '+s+' 步，拍下这张图';$('idx').textContent='第 '+(i+1)+' / 40 帧';
$('cap').innerHTML='从这张图开始，学习<em>第 '+(s+1)+(end===s+1?'':' 至 '+end)+' 步</em>，共 '+(end-s)+' 步。';
$('timeline').innerHTML='<rect x="22" y="18" width="586" height="20" rx="3" fill="#e7eef2"/><rect x="'+x(s)+'" y="18" width="'+(x(end)-x(s))+'" height="20" fill="#00816a"/>'+A.starts.map(z=>'<path stroke="'+(z===s?'#c85b16':'#839ba9')+'" stroke-width="'+(z===s?4:1.5)+'" d="M '+x(z)+' 9 v 8"/>').join('')+[0,50,100,150,200,222].map(v=>'<text x="'+x(v)+'" y="60" text-anchor="middle" fill="#4b6376">'+v+'</text>').join('');
$('p').disabled=i===0;$('n').disabled=i===39}
$('t').oninput=fast;for(let [name,d]of [['p',-1],['n',1],['tail',40]])$(name).onclick=()=>{$('t').value=+$('t').value+d;fast()}
let idx=4,hidden=false;
function follow(){let s=B.starts[idx],h=B.target-s,seg=[B.left.slice(s,s+51),B.mid.slice(s,s+51),B.right.slice(s,s+51)],lo=Math.min(...seg.flat()),hi=Math.max(...seg.flat()),x=k=>25+k*11.6,y=a=>26+118*(hi-a)/(hi-lo),colors=['#137768','#5245b0','#bd4f13'];
$('fm').src=B.images[idx];$('fc').textContent='执行完第 '+s+' 步，三条路线画面相同';
[...$('buttons').children].forEach((v,i)=>v.setAttribute('aria-pressed',i===idx));
$('desc').textContent='目标在第 204 步，距离此刻还有 '+h+' 步。';
$('plot').innerHTML='<rect x="25" y="13" width="580" height="140" fill="#f3f7f8"/>'+seg.map((q,j)=>'<polyline points="'+q.map((v,k)=>[x(k),y(v)].join(',')).join(' ')+'" stroke="'+colors[j]+'" stroke-width="3" fill="none"/>'+(hidden?'':'<circle cx="'+x(h)+'" cy="'+y(q[h])+'" r="6" stroke="white" stroke-width="2" fill="'+colors[j]+'"/>')).join('')+(hidden?'':'<path d="M '+x(h)+' 8 V 156" stroke-dasharray="3 4" stroke="#38566c"/>')+[0,10,20,30,40,50].map(v=>'<text x="'+x(v)+'" y="175" fill="#49647a" text-anchor="middle">'+(v+s)+'</text>').join('');
$('why').textContent=hidden?'隐藏后，模型仍要学习三条不同的动作，但不知道你这次选了哪条。':'给出任一目标，模型要补出整段动作。圆点是告诉模型的目标，曲线是要学的答案。';
$('hide').textContent=hidden?'显示目标':'试试隐藏目标'}
B.starts.forEach((v,i)=>{let b=document.createElement('button');b.textContent='第 '+v+' 步';b.onclick=()=>{idx=i;follow()};$('buttons').appendChild(b)})
$('hide').onclick=()=>{hidden=!hidden;document.querySelectorAll('.info b').forEach(b=>b.style.visibility=hidden?'hidden':'visible');follow()};fast();follow();
</script></html>"""
f=Path(sys.argv[2]);f.parent.mkdir(parents=True,exist_ok=True)
f.write_text(page.replace('%%DATA%%',json.dumps(data,ensure_ascii=False)),encoding='utf-8')
