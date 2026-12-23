"""Build a standalone viewer of the 93 measured response curves, with no network dependencies."""
from pathlib import Path
import json,sys
P=Path(__file__).resolve().parent
DATA=json.loads((P/'baseline159.json').read_bytes())
assert len(DATA['cases'])==93 and sum(len(c['angles'])for c in DATA['cases'])==440
def render():
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>一个目标能改变多少动作 · GAR 44k</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#153041;background:#f1f5f6;font:16px/1.6 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1100px;margin:24px auto;padding:0 18px}h1,h2,p{margin:0 0 8px}h1{font-size:clamp(22px,4vw,31px)}h2{font-size:21px}.muted{color:#496473;font-size:14px}
#tabs,.flex{display:flex;flex-wrap:wrap;gap:10px;margin:16px 0}select,button,article{color:inherit;border-radius:10px;border:1px solid #cbdadf;background:white;padding:9px 13px;font:inherit}button,select{cursor:pointer}button{text-align:left}button b{display:block;font-size:23px}#tabs button{flex:1;min-width:108px}.on{background:#163f50;color:white;border-color:#163f50}article{padding:20px;margin-bottom:14px}.grid{display:grid;grid-template-columns:1.65fr 1fr;gap:18px}svg{width:100%;font-size:14px;display:block}table{width:100%;border-collapse:collapse}td,th{padding:8px 5px;text-align:right;border-bottom:1px solid #dfebee}th{font-size:14px}.t{color:#a64a07}.a{color:#006e68}#delta{font-size:18px;font-weight:650;margin-top:18px}.flex button:hover{border-color:#00827e}#note{font-size:14px}
@media(max-width:730px){.grid{grid-template-columns:1fr}article{padding:12px}#tabs button{min-width:93px}main{padding:0 9px}}
</style><main>
<p class="muted">GAR 152 · 44k　/　93 组同画面测试　/　440 次模型输出</p>
<h1>换一个引导目标，模型跟着动了多少？</h1>
<p>搬运时跟得明显。抓取时，即使指定了不同的手腕角度，模型仍偏向同一个抓姿。</p>
<p class="muted">选阶段查看。下方百分比是六关节响应幅度的中位数，100% 表示沿目标方向改变了同样多。</p>
<div id="tabs"></div>
<div class="flex"><select id="pick" aria-label="选择场景"></select><button id="prev">前一组</button><button id="next">后一组</button><button id="one">104 抓物</button><button id="two">281 搬运</button></div>
<article><h2 id="title"></h2><p id="sub" class="muted"></p>
<div class="grid"><div><b class="t">● 教师目标</b>　<b class="a">◆ 模型输出</b>
<svg id="plot" role="img" aria-label="目标及模型输出角度" viewBox="0 0 560 295"></svg></div>
<div><table><thead><tr><th>路线档位</th><th class="t">目标</th><th class="a">输出</th></tr></thead><tbody id="rows"></tbody></table><p id="delta"></p><p id="note"></p></div></div></article>
<p class="muted">图中选各场景目标变化最大的一个关节。只改目标值，保持相机画面、状态、任务文字、噪声和目标时刻相同。25% 和 75% 用于检查未加入训练的中间目标。各点是不同路线，横轴不表示时间。闭环任务成功率另测。</p>
</main><script>
const d=DATAHERE, cn={grasp:"抓取",handle:"握把",carry:"搬运",place:"放置",retreat:"重抓撤手"},el=k=>document.getElementById(k),p=el('pick');
let items=[];
function load(stage,id){
 items=d.cases.filter(r=>r.stage===stage).sort((a,b)=>a.seed-b.seed);
 el("tabs").innerHTML=Object.keys(cn).map(k=>'<button class="'+(k===stage?'on':'')+'" data-k="'+k+'">'+cn[k]+' · '+d.aggregate[k].groups+' 组<b>'+(100*d.aggregate[k].gain).toFixed(2)+'%</b></button>').join('');
 el("tabs").querySelectorAll("button").forEach(b=>b.onclick=()=>load(b.dataset.k));
 p.innerHTML=items.map((r,i)=>'<option value="'+i+'">初景 '+r.seed+'　'+(i+1)+' / '+items.length+'</option>').join('');
 p.selectedIndex=Math.max(0,items.findIndex(r=>r.seed===id));show();
}
function show(){
 const r=items[p.selectedIndex],a=Object.entries(r.angles).sort((u,v)=>+u[0]-v[0]),v=a.flatMap(e=>e[1]),lo=Math.min(...v),hi=Math.max(...v),span=Math.max(.001,hi-lo);
 el("title").textContent=r.seed+" 号 · "+cn[r.stage]+" · "+(r.arm==="left"?"左":"右")+"臂第 "+r.joint+" 关节";
 el("sub").textContent="已执行 "+r.at+" 步，目标在未来第 "+r.ahead+" 步。";
 const x=t=>78+435*t,y=q=>242-215*(q-lo)/span,fmt=q=>q.toFixed(2)+"°";
 let s="";
 for(let j=0;j<=4;j++){let q=lo+j*span/4;s+='<path stroke="#d3e2e7" d="M70 '+y(q)+'h455"/><text fill="#455c6b" x="65" y="'+(y(q)+5)+'" text-anchor="end">'+fmt(q)+'</text>'}
 for(let i=0;i<2;i++){let color=i?'#008179':'#b9540b';
 s+='<polyline stroke="'+color+'" points="'+a.map(([t,b])=>x(+t)+','+y(b[i])).join(" ")+'" fill="none" stroke-width="3" '+(i?'':'stroke-dasharray="6 5"')+'/>';
 for(const [t,b]of a){let X=x(+t),Y=y(b[i]);s+=i?'<path d="M'+X+' '+(Y-6)+'l6 6 -6 6 -6 -6z" fill="'+color+'"/>':'<circle cx="'+X+'" cy="'+Y+'" r="6" stroke="'+color+'" stroke-width="3" fill="white"/><text fill="#455c6b" x="'+X+'" y="271" text-anchor="middle">'+(+t*100)+'%</text>'}}
 el("plot").innerHTML=s;
 el("rows").innerHTML=a.map(([t,b])=>'<tr><td>'+(+t*100)+'%</td><td class="t">'+fmt(b[0])+'</td><td class="a">'+fmt(b[1])+'</td></tr>').join('');
 let change=i=>fmt(a[a.length-1][1][i]-a[0][1][i]);
 el("delta").textContent="从 0% 到 100%，目标变化 "+change(0)+"，输出变化 "+change(1)+"。";
 el("note").textContent="该组整条手臂在目标时刻的响应为 "+(r.gain*100).toFixed(2)+"%，其余时刻为 "+(r.other_steps*100).toFixed(2)+"%。";
}
p.onchange=show;
for(const [id,i] of [['prev',-1],['next',1]])el(id).onclick=()=>{p.selectedIndex=(p.selectedIndex+items.length+i)%items.length;show()};
el('one').onclick=()=>load("grasp",104);el('two').onclick=()=>load("carry",281);load("grasp",104);
</script></html>""".replace("DATAHERE",json.dumps(DATA,separators=(',',':')))
if __name__=='__main__':
    out=Path(sys.argv[1])
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_bytes(render().encode())
