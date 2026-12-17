"""Create a standalone comparison using original, unmodified recorded views."""
from pathlib import Path
import json, sys

page = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>抽屉 · 六局同画面不同动作</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:28px 4% 42px;max-width:1370px;color:#132e39;background:#f5f6f4;font:16px/1.6 system-ui,'Microsoft YaHei',sans-serif}
p,h1,h2{margin:0 0 .5rem}h1{font-size:clamp(24px,2.8vw,36px);letter-spacing:.01em}h2{font-size:20px}small,.sub{color:#526770}
.kicker{font:700 13px/1.5 system-ui;letter-spacing:.09em;color:#006b62;margin-bottom:12px}
button{cursor:pointer;background:white;color:inherit;border:1px solid #cbd3d2;border-radius:7px;padding:7px 15px;font:inherit}
button[aria-pressed=true]{background:#124a50;color:white;border-color:#124a50}
nav{display:flex;gap:9px;flex-wrap:wrap;margin:15px 0}.lead{border-top:1px solid #cdd6d6;padding:14px 0 3px}
#subtitle{font-weight:650;margin-bottom:7px;font-size:18px}.switch{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.switch span{margin-right:auto;font-size:14px}.switch button{padding:4px 12px;font-size:14px}
section{margin:12px 0;background:#fff;border-radius:10px;padding:14px 16px;border:1px solid #dde2df}
.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}figure{margin:0;min-width:0;overflow:hidden}
img{display:block;width:100%;border-radius:5px;aspect-ratio:4/3}
figcaption{padding:4px 0;font-size:14px}.no{display:grid;place-content:center;background:#f0f4f2;border-radius:5px;color:#53746a;text-align:center;font-size:14px;aspect-ratio:4/3}
.ok{color:#127053}.bad{color:#a24c37}.match{color:#00756f;font-weight:700}strong{font-weight:650}
footer{font-size:14px;color:#526770} @media(max-width:740px){.grid{grid-template-columns:repeat(2,1fr)}body{padding:14px}section{padding:10px}}
</style>
<main><div class="kicker">ROBOTWIN　 /　抽屉任务　 /　原生相机记录</div>
<h1>画面一样，放下的地方可以不同</h1>
<p>从旧回中 44.5k 换到放置纠偏 25k。两边都用槽 1 50k、重抓 46.5k 和相同的放置调度。六局分别回放物理，独立检查成败。</p>
<nav id="seeds"></nav><div class="lead"><div id="subtitle"></div><p id="tip"></p></div>
<div class="switch"><span class="sub">前两列是两边相同的观测。后两列显示各自接下来的画面。</span><button id="head">头相机</button><button id="hand">左腕</button></div>
<div id="gallery"></div></main>
<footer>每张图对应模型一次推理前的输入。最后一次取图与终局之间仍会执行动作，动作块内成功后没有额外照片。<br>
数据来自两套完整评测记录。新配置共 1,153 次取图，1,142 次可用旧记录复现，11 次需要另拍。此比例只表示取图次数，不代表整轮提速。</footer>
<script>
const payload=__ROWS__, photos=__PHOTOS__;
let camera=0, selected=563
const elem=k=>document.getElementById(k)
function button(k,title,fn,active){let b=elem(k);b.textContent=title;b.onclick=fn;b.setAttribute('aria-pressed',String(active))}
function change(s){selected=s;draw()}
function draw(){
  let r=payload.find(x=>x.seed===selected)
  elem('seeds').innerHTML=payload.map(e=>'<button id="s'+e.seed+'"></button>').join('')
  for(let item of payload)button('s'+item.seed,'种子 '+item.seed,()=>change(item.seed),item.seed===selected)
  button('head','头相机',()=>{camera=0;draw()},!camera);button('hand','左腕',()=>{camera=1;draw()},!!camera)
  elem('subtitle').textContent='种子 '+r.seed+'　·　新提示在 '+r.actions+' 步内'+(r.won?'完成':'未完成')+'　·　'+r.hits.length+' 次可复用，'+r.misses.length+' 次需补拍'
  let note=r.misses.length?'第 '+r.misses[0]+' 步需要根据新的现场拍摄。':'新提示随后在本次动作块内完成了放置，不用再拍照。'
  elem('tip').textContent='前 '+(r.first_diff-1)+' 步的动作相同，第 '+r.first_diff+' 个动作开始不同。'+note
  elem('gallery').innerHTML=['old','new'].map((m,i)=>{
    let won=i?r.won:r.old_won,v=photos[r.seed+'-'+m], frames=''
    for(let j=0;j<4;j++){
      let e=v[j], caption=['接手前','最后一次相同输入','随后一次取图','本局最后一次取图'][j]
      if(!e){frames+='<figure><div class="no">'+(j===2?'已完成，未再取图':v.length===3?'上一张即最后一次取图':'已结束')+'</div></figure>';continue}
      frames+='<figure><img alt="'+m+' '+e.t+'" src="data:image/png;base64,'+e.imgs[camera]+'"><figcaption class="'+(j===1?'match':'')+'">第 '+e.t+' 步　'+caption+'</figcaption></figure>'
    }
    return '<section><h2>'+(i?'新放置纠偏 · 25k':'旧回中 · 44.5k')+'　<span class="'+(won?'ok':'bad')+'">'+(won?'成功':'失败')+'</span></h2><div class="grid">'+frames+'</div></section>'
  }).join('')
}
draw()
</script></html>"""
if __name__ == '__main__':
    images=json.loads(Path(sys.argv[1]).read_text())
    rows=json.loads(Path(sys.argv[2]).read_bytes())['physics']['cases']
    for r in rows:
        a,b=[images[str(r['seed'])+'-'+m] for m in ('old','new')]
        assert a[:2]==b[:2] and a[1]['t']==r['hits'][-1]
    Path(sys.argv[3]).write_text(page.replace('__ROWS__',json.dumps(rows)).replace('__PHOTOS__',json.dumps(images)),encoding='utf8')
