"""Build the standalone five-task loss chart, optionally serving only this HTML on loopback."""
import argparse
import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent


def build(source):
    data = json.loads(source.read_bytes())
    edges = data.get('boundaries') or json.loads((HERE/'budget182.json').read_bytes())['checks']['edges']
    raw = data['loss']
    points = sorted((int(x), float(y)) for x, y in (raw.items() if isinstance(raw, dict) else raw))
    steps = data.get('steps', [])
    fine = [(int(x), float(y)) for x, y in steps] if isinstance(steps, list) else []
    for series, stride in ((points, 500), (fine, 100)):
        assert all(x % stride == 0 and 0 < x <= 200000 and math.isfinite(y) and y > 0 for x, y in series)
        assert all(b[0] > a[0] for a, b in zip(series, series[1:]))
    assert points and all(x == i * 500 for i, (x, _) in enumerate(points, 1))
    payload = dict(points=points, fine=fine, asof=data.get('asof') or data['stamp'], phase=data.get('phase',''),
                   edges=sorted(set([0, *map(int, edges), 200000])))
    return PAGE.replace('__DATA__', json.dumps(payload, ensure_ascii=False, allow_nan=False).replace('<', '\\u003c'))


def serve(file, port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_HEAD(self):
            self.do_GET(True)

        def do_GET(self, head=False):
            if self.path.split('?')[0] not in ('/', '/' + file.name):
                return self.send_error(404)
            body = file.read_bytes()
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Cache-Control', 'no-cache')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            if not head:
                self.wfile.write(body)

    ThreadingHTTPServer(('127.0.0.1', port), Handler).serve_forever()


PAGE = r'''<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>五任务联合训练 · Loss 曲线 · GAR 182</title>
<style>
:root{font:15px/1.55 system-ui,"Microsoft YaHei",sans-serif;color:#172f40;--ink:#172f40;--muted:#536d80;--line:#dbe4e9;--green:#006c61;--orange:#bf691b;--fine:#a3b8c8;background:#f3f6f8;font-variant-numeric:tabular-nums}
*{box-sizing:border-box}
body,h1,h2,p{margin:0}main{max-width:1250px;margin:auto;padding:24px}
header,.row,.legend,nav,.minihead{display:flex;align-items:center;gap:12px;justify-content:space-between;flex-wrap:wrap}
header{margin-bottom:18px}header>div{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
h1{font-size:clamp(21px,2.5vw,29px);letter-spacing:-.04em}h2{font-size:18px}
strong{font-weight:650}.badge{font-size:13px;background:#163849;color:white;padding:4px 9px;border-radius:5px;letter-spacing:1px}
small,.fine,footer{font-size:13px;color:var(--muted)}a{color:var(--green);text-underline-offset:4px}
.summary,.board,.mini{background:white;border:1px solid var(--line);border-radius:14px}
.summary{display:grid;grid-template-columns:repeat(4,1fr);padding:17px 0;margin-bottom:15px}
.stat{padding:0 23px}.stat+.stat{border-left:1px solid var(--line)}.big{display:block;font-weight:650;font-size:clamp(22px,2.3vw,30px);line-height:1.3}
.big span{font-size:14px;color:var(--muted);font-weight:400}
.green{color:var(--green)}.gold{color:#975116}
.progress{height:5px;background:#e7eef0;border-radius:5px;margin-top:10px}.progress i{display:block;height:100%;background:var(--green);border-radius:5px}
.board{padding:18px 22px 14px}
nav{gap:4px}button{font:inherit;cursor:pointer;color:inherit;background:transparent;border:0;padding:6px 13px;border-radius:6px;font-size:14px}
button[aria-pressed=true]{background:#163849;color:white}
button:hover:not([aria-pressed=true]),.mini:hover{background:#f5fbfa}button:focus-visible,.plot:focus-visible{outline:2px solid #09766e;outline-offset:3px}
.legend{justify-content:flex-start;gap:8px 22px;color:var(--muted);margin:9px 0;font-size:13px}
.legend span{display:flex;gap:7px;align-items:center}.legend [hidden]{display:none}.legend i{width:20px;border-top:3px solid var(--green)}
.legend .f{border-top:2px solid var(--fine)}.legend .e{border-top:2px dashed var(--orange)}.legend .m{background:#fff;border:2px solid #b9531f;border-radius:50%;width:10px;height:10px}
svg{width:100%;display:block;overflow:visible;touch-action:pan-y}svg text{fill:var(--muted);font:12px system-ui,sans-serif;font-variant-numeric:tabular-nums}
.plot{position:relative;outline-offset:3px}.plot svg{cursor:crosshair}
.flag{position:absolute;top:5px;display:none;background:#153548;color:white;border-radius:8px;font-size:13px;padding:9px 12px;box-shadow:0 3px 15px #19334420;pointer-events:none}
.flag div+div{color:#c4f4ea}.readout{min-height:23px;margin-top:8px;color:var(--muted);font-size:13px}
.grid{display:grid;grid-template-columns:repeat(2,1fr);gap:13px;margin:14px 0}.mini{padding:14px 16px 12px;min-width:0;text-align:left}
.minihead{gap:6px}.minihead strong{font-size:16px}.mini .fine{display:block;margin-top:2px}.mini svg{margin-top:10px}
footer{padding:0 3px 12px}footer p+p{margin-top:4px}
@media(max-width:820px){main{padding:14px}.summary{grid-template-columns:1fr 1fr;row-gap:16px}.stat{padding:0 14px}.stat:nth-child(3){border:0}.grid{grid-template-columns:1fr}.board{padding:12px}header{gap:6px}.mini{padding:12px}.legend{gap:5px 10px}.legend span{font-size:12px}button{padding:5px 8px}}
@media(max-width:420px){main{padding:9px}.stat{padding:0 9px}.big span,small,.fine{font-size:12px}.legend i{width:14px}nav{gap:1px}button{font-size:13px;padding:6px}.flag{font-size:12px;padding:6px 8px}}
</style></head>
<body><main>
<header><div><span class="badge">GAR 182</span><h1>五任务联合训练 · Loss</h1></div>
<div><small id="time"></small><a id="limit" href="#100k">截至 100,000 步</a><a href="#" id="csv" download="gar-loss182.csv">下载数据</a></div></header>
<div class="summary">
<div class="stat"><small>已存档步数</small><div class="big" id="progress"></div><div class="progress"><i id="bar"></i></div></div>
<div class="stat"><small>最新存档 loss</small><div class="big" id="latest"></div><small id="lastStep"></small></div>
<div class="stat"><small>最低存档 loss</small><div class="big green" id="lowest"></div><small id="lowStep"></small></div>
<div class="stat"><small>最近 5,000 步均值变化</small><div class="big" id="change"></div><small id="compare"></small></div>
</div>
<section class="board">
<div class="row"><h2 id="title"></h2><nav id="scales" aria-label="展示范围"></nav></div>
<div class="legend"><span><i></i>500 步存档均值</span><span id="sub"><i class="f"></i>100 步日志均值</span><span><i class="e"></i>缓存换段</span><span><i class="m"></i>最低存档</span></div>
<div class="plot" id="focus" tabindex="0" role="group" aria-label="训练损失，左右方向键逐个读数"></div>
<p class="readout" id="readout"></p>
</section>
<div class="grid" id="minis"></div>
<footer><p>绿色为每 500 步的精确训练均值，灰色为每 100 步的日志均值，日志值已舍入。涨跌幅按最近存档计算，比较相邻两个等长窗口的均值。</p>
<p>全程使用对数纵轴，局部曲线按各自的数值范围线性显示。</p>
<p>橙色虚线表示缓存换段。换段会改变可抽取的部分训练样本，训练步数连续。图中已排除缓存预建与评测。</p></footer>
</main>
<script>
const {points,fine,edges,asof,phase}=__DATA__;
const mid=location.hash==='#100k';
const P=mid?points.filter(([x])=>x<=100000):points, F=mid?fine.filter(([x])=>x<=100000):fine;
window.addEventListener('hashchange',()=>location.reload());
const $=id=>document.getElementById(id), int=n=>n.toLocaleString('en-US'), loss=y=>y.toFixed(6);
const percent=n=>(n>0?'+':'')+n.toFixed(1)+'%', avg=rows=>rows.reduce((s,r)=>s+r[1],0)/rows.length;
const last=P.at(-1), end=last[0], best=P.reduce((a,b)=>b[1]<a[1]?b:a), stop=Math.max(end,F.at(-1)?.[0]||0);
const windows=[0,50000,20000,5000,1000], label=v=>v?'近 '+int(v)+' 步':'全程';
$('time').textContent='北京时间 '+asof+(/[\u4e00-\u9fff]/.test(phase)?' · '+phase:'');
if(mid){
  $('time').textContent='10 万步中点 · 评测前';
  $('limit').textContent='查看最新记录';$('limit').href='#latest';
  $('csv').download='gar-loss182-100k.csv';
}
$('progress').innerHTML=int(end)+'<span> / 200,000</span>';
$('bar').style.width=end/2000+'%';
$('latest').textContent=loss(last[1]); $('lastStep').textContent='第 '+int(end)+' 步';
$('lowest').textContent=loss(best[1]); $('lowStep').textContent='第 '+int(best[0])+' 步';
const before=avg(P.slice(-20,-10)), recent=avg(P.slice(-10)), change=(recent/before-1)*100;
$('change').textContent=percent(change);$('change').className='big '+(change<0?'green':'gold');
$('compare').textContent=loss(before)+' → '+loss(recent);
if(!F.length)$('sub').hidden=true;
const series=new Map(F);const saved=new Map(P);
const keys=Array.from(new Set([...series.keys(),...saved.keys()])).sort((a,b)=>a-b);
const csv=['step,loss_100_log,loss_500_checkpoint',...keys.map(x=>[x,series.get(x),saved.get(x)].join(','))].join('\r\n');
$('csv').href=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));
let range=0;
function select(v){range=v;draw();$('scales').scrollIntoView({block:'nearest'});}
for(const v of windows){
  const b=document.createElement('button');b.textContent=v?int(v/1000)+'k 步':'全程';
  b.onclick=()=>select(v);b.setAttribute('aria-label',label(v));$('scales').appendChild(b);
}
function chart(node,v,mini){
  const w=Math.round(node.getBoundingClientRect().width),h=mini?136:(w<500?254:282);
  const l=mini?55:65,r=9,top=11,base=h-26,span=w-l-r;
  const start=v?Math.max(0,stop-v):0;
  const rows=P.filter(([x])=>x>=start),fine=F.filter(([x])=>x>=start);
  const values=[...rows,...fine].map(r=>r[1]),log=v===0;
  const lift=y=>log?Math.log10(y):y, hi=lift(Math.max(...values)),lo=lift(Math.min(...values));
  const gap=(hi-lo||0.0001)*.075,upper=hi+gap,lower=lo-gap;
  const X=x=>l+(x-start)/(stop-start)*span,Y=y=>base-(lift(y)-lower)/(upper-lower)*(base-top);
  const path=(data,color,width)=>'<path fill="none" stroke="'+color+'" stroke-width="'+width+'" stroke-linejoin="round" stroke-linecap="round" d="'+data.map(([x,y],i)=>(i?'L':'M')+X(x).toFixed(2)+' '+Y(y).toFixed(2)).join(' ')+'"/>';
  const line=(x1,y1,x2,y2,color,dash='')=>'<line x1="'+x1+'" x2="'+x2+'" y1="'+y1+'" y2="'+y2+'" stroke="'+color+'" stroke-dasharray="'+dash+'"/>';
  const text=(x,y,content,anchor='end')=>'<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'">'+content+'</text>';
  const dot=(x,y,stroke,fill='#fff',radius=4)=>'<circle cx="'+X(x)+'" cy="'+Y(y)+'" r="'+radius+'" fill="'+fill+'" stroke="'+stroke+'" stroke-width="2"/>';
  let s='<svg role="img" aria-label="'+label(v)+'训练损失" viewBox="0 0 '+w+' '+h+'">';
  const nt=mini?3:5;
  for(let i=0;i<=nt;i++){
    const t=upper-(upper-lower)*i/nt,a=log?10**t:t,y=Y(a);
    s+=line(l,y,w-r,y,'#dfe7eb')+text(l-8,y+4,a.toFixed(a>=.1?3:a>=.01?4:mini?5:6));
  }
  const ticks=mini||w<470?2:w<740?4:v===1000?5:8;
  for(let i=0;i<=ticks;i++){
    const value=Math.round(start+(stop-start)*i/ticks);
    s+=text(X(value),h-4,int(value),!i?'start':i===ticks?'end':'middle');
  }
  for(const k of edges)if(k>start&&k<stop)s+=line(X(k),top,X(k),base,'#bf691b','4 4');
  s+=path(fine,'#a3b8c8',mini?1:1.4)+path(rows,'#006c61',mini?2:2.4);
  if(v&&v<=5000)for(const [x,y]of rows)s+=dot(x,y,'#006c61','#fff',2.4);
  s+=dot(...last,'#006c61','#006c61',3);
  if(best[0]>=start)s+=dot(...best,'#b9531f','#fff',4.1);
  node.innerHTML=s+'<g class="cross"></g></svg>';
  if(mini)return;
  node.insertAdjacentHTML('beforeend','<div class="flag"></div>');
  const cross=node.querySelector('.cross'),flag=node.querySelector('.flag'),times=keys.filter(x=>x>=start);
  let idx=times.length-1;
  const tooltip=i=>{
    idx=Math.max(0,Math.min(times.length-1,i));const x=times[idx],px=X(x);
    const a=saved.get(x),b=series.get(x),part=edges.findIndex(k=>k>=x);
    cross.innerHTML=line(px,top,px,base,'#34586a')+(a?dot(x,a,'#006c61'):'')+(b?dot(x,b,'#6d8b9f'):'');
    const msg='<div>第 '+int(x)+' 步　·　第 '+part+' 段</div>';
    flag.innerHTML=msg+(a?'<div>500 步　'+loss(a)+'</div>':'')+(b?'<div>100 步　'+loss(b)+'</div>':'');
    flag.style.display='block';
    flag.style.left=Math.max(0,Math.min(w-flag.offsetWidth,px>w*.6?px-flag.offsetWidth-10:px+10))+'px';
  };
  node.onpointermove=node.onpointerdown=e=>{
    const step=start+(e.clientX-node.getBoundingClientRect().left-l)/span*(stop-start);
    const i=times.findIndex(x=>x>=step);
    tooltip(i<0?times.length-1:i&&step-times[i-1]<times[i]-step?i-1:i);
  };
  node.onblur=node.onpointerleave=()=>{cross.innerHTML='';flag.style.display='none';};
  node.onkeydown=e=>{
    if(['ArrowLeft','ArrowRight','Home','End'].includes(e.key)){
      e.preventDefault();tooltip(({ArrowLeft:idx-1,ArrowRight:idx+1,Home:0,End:times.length-1})[e.key]);
    }
  };
}
function draw(){
  $('title').textContent=label(range)+(range?' · 线性轴':' · 对数轴');
  Array.from($('scales').children).forEach((b,i)=>b.setAttribute('aria-pressed',windows[i]===range));
  $('readout').textContent='第 '+int(range?stop-range:0)+' – '+int(stop)+' 步　·　移到曲线上或用方向键查看读数，点击下方小图放大。';
  chart($('focus'),range,false);$('minis').replaceChildren();
  for(const v of windows.slice(1)){
    const n=v/500,a=avg(P.slice(-2*n,-n)),b=avg(P.slice(-n));
    const card=document.createElement('button');card.className='mini';
    card.innerHTML='<span class="minihead"><strong>'+label(v)+'</strong><strong class="'+(a>b?'green':'gold')+'">'+percent((b/a-1)*100)+'</strong></span><span class="fine">前一窗口 '+loss(a)+' → 当前 '+loss(b)+'</span><div></div>';
    card.onclick=()=>{select(v);$('focus').focus({preventScroll:true})};$('minis').appendChild(card);
    chart(card.lastElementChild,v,true);
  }
}
draw();window.addEventListener('resize',draw);
</script></body></html>'''


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('html', type=Path)
    parser.add_argument('--serve', type=int)
    args = parser.parse_args()
    args.html.write_text(build(args.source), encoding='utf-8')
    if args.serve:
        serve(args.html, args.serve)
