"""Build the small, offline case viewer from compressed verification clips."""
from pathlib import Path
import json,sys,base64,hashlib
where=Path(sys.argv[1])
cards=[]
def b64(b):return base64.b64encode(b).decode()
for key in ['xvla','xvla8','fast','pear','ora','ora_offset']:
    meta=where/(key+'.json')
    if not meta.exists():continue
    info=json.loads(meta.read_bytes())
    raw=meta.with_suffix('.mp4').read_bytes()
    expected=not key.startswith('ora')
    assert info['model']==key.split('_')[0].rstrip('8') and info['official']==expected and info['after_200']['success']==expected and hashlib.sha256(raw).hexdigest()==info['video_sha256']
    info['slug']=key
    if not expected:
        assert info['mode']==('direct' if key=='ora' else 'offset') and info['steps']==400
    info['source']='data:video/mp4;base64,'+b64(raw)
    cards.append(info)
assert cards
markup="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RoboTwin · 放入抽屉</title>
<style>
*{box-sizing:border-box}body{background:#f5f6f7;margin:0;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",sans-serif;color:#14273c}main{max-width:1080px;margin:auto;padding:32px 28px}.top{font-size:12px;color:#627286;font-weight:600;letter-spacing:.08em}h1{font-size:28px;letter-spacing:-.03em;margin:9px 0 8px}p{margin:4px 0;line-height:1.65}.muted{color:#56697d;font-size:14px}button{cursor:pointer;font-size:15px;padding:9px 18px;border-radius:6px;border:1px solid #d1d9e1;background:white;color:#284059;font-weight:600}button.sel{background:#163b59;color:white;border-color:#163b59}nav{display:flex;gap:8px;flex-wrap:wrap;margin:18px 0}article{background:white;border:1px solid #dee4eb;border-radius:12px;padding:18px 22px}.bar{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:12px}h2{font-size:19px;margin:2px 0}#ok.fail{color:#962f15;background:#feebe6}#ok{color:#126246;background:#e7f6ed;font-size:14px;font-weight:600;border-radius:6px;padding:6px 10px}video{width:100%;display:block;background:#10191f;border-radius:0 0 6px 6px;min-height:120px}.heads{margin-top:14px;display:grid;grid-template-columns:1fr 1fr 1fr;text-align:center;background:#173042;color:#d7e1e7;border-radius:6px 6px 0 0;font-size:13px;padding:8px 0}.row{display:flex;flex-wrap:wrap;gap:12px 30px;font-size:14px;margin:12px 0 14px}.row b{font-family:Consolas,monospace;font-size:17px;color:#0d6357}#phase{font-size:15px;margin:8px 0 12px;padding:10px 12px;background:#eef5f6;border-left:3px solid #147a72;border-radius:4px;color:#20394a;line-height:1.55}#phase:empty{display:none}#position{font-size:14px;color:#155e6a;font-weight:600}#text{font-size:14px;color:#31465e}#method{font-size:15px;margin-top:10px}footer{font-size:13px;color:#5e7288;margin-top:14px;line-height:1.65}a{color:#215a77}#jump{display:flex;gap:6px;flex-wrap:wrap;margin:4px 0 18px}#jump button{font-size:13px;padding:6px 9px;font-weight:500;border:1px solid #b2cbda;background:#eef7fa;color:#23425a}#jump button:hover{background:#d5edf2}#jump b{font-family:monospace;color:#148573}details{font-size:13px;margin-top:13px}summary{cursor:pointer}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f6f8fa;padding:12px}select{border:1px solid #d1d9e1;background:white;padding:4px;border-radius:5px}@media(max-width:640px){main{padding:16px 8px}article{padding:10px}h1{font-size:22px}button{padding:7px 9px}}
</style>
<main><div class="top">ROBOTWIN 2.0　 /　 GAR 183　 /　 CLEAN</div><h1>双臂协作，把物品放进抽屉</h1><p class="muted">固定 192 个初景中的单次实测。每秒播放 20 个控制步，模型计算时的等待不在录像中。</p><nav id="tabs"></nav>
<article><div class="bar"><h2 id="title"></h2><div id="ok"></div></div><p id="method"></p><p id="text"></p>
<div class="heads"><span>头相机</span><span>左腕</span><span>右腕</span></div>
<video controls muted playsinline preload="auto" id="v"></video>
<div class="bar" style="padding:10px 0"><span id="position"></span><span class="muted" id="mode"></span><label>速度 <select id="speed"><option>0.25</option><option>0.5</option><option selected>1</option><option>2</option></select></label></div>
<div id="phase"></div><div id="jump" aria-label="跳到动作"></div><div id="numbers" class="row"></div><p class="muted">执行结束后再静置 200 个物理小步。上方数值取自静置后的物理状态。点按动作可跳到首次达到对应条件的画面。</p><details><summary>逐例核验信息</summary><pre id="proof"></pre></details></article>
<footer>每行画面来自同一次仿真，三个相机同一时刻取图。只展示记录到的画面。不代表 192 局总体成功率。　<a href="__URL__">项目记录</a></footer></main>
<script>
const data=__DATA__, el=id=>document.getElementById(id),video=el('v'),names={xvla:'X-VLA',fast:'Fast-RUA',pear:'PEAR',ora:'Ora'};let m;
function frame(){if(!m)return;let index=Math.min(m.snapshots-1,Math.floor(video.currentTime*m.fps+0.0001));el('position').textContent='控制步 '+m.steps_shown[index]+' / '+m.steps;
let label='',s=m.steps_shown[index];
if(m.stages){let j=m.stages.findIndex(x=>s<=x[0]);if(j>=0){const [end,note]=m.stages[j],start=j===0?1:m.stages[j-1][0]+1;label=(m.model==='pear'?'看图决策 ':'一次生成的运动指令 ')+(j+1)+' / '+m.stages.length+'　·　第 '+start+'–'+end+' 步　'+note;}}
if(m.model==='ora'){label=m.mode==='direct'?'第 50 步，左手目标向上 104.3 mm，实测向上 104.4 mm。成功示范已向下 166.3 mm。':'先保持 5 步，再按上一轮目标执行。本次 80 次预测，实际执行其中 79 段。';}
el('phase').textContent=label;}
function select(i) {
  video.pause();m=data[i]; const key=m.model;video.src=m.source;video.playbackRate=Number(el('speed').value);
  Array.from(el('tabs').children).forEach((e,j)=>e.className=i===j?'sel':'');
  el('ok').className=m.official?'':'fail';
  el('ok').textContent=m.official?'成功　·　静置后仍通过':'未成功　·　400 步结束';
  el('title').textContent=names[key]+'　·　种子 '+m.seed+'　·　'+(m.tuned?'单任务拟合':'发布权重');
  el('method').textContent=m.description||'';
  el('text').textContent=m.instruction;
  el('mode').textContent=(m.continuous?'逐控制步画面':'观测时刻画面')+'　'+m.snapshots+' 帧';
  let jumps=el('jump');jumps.replaceChildren();
  const titles={start:'开始',pull10:'抽屉拉开 10 cm',lift5:'物品抬高 5 cm',align:'物品对准落区',pass:'判定成功',early:'前 50 步', approach:'前移完毕',clamp:'夹紧把手',transfer:'到抽屉上方',q1:'四分之一',mid:'中段',q3:'四分之三',stop:'结束未成功'};
  for(const [k,step] of Object.entries(m.chapters||{})){
    let b=document.createElement('button');b.innerHTML=titles[k]+'　<b>'+step+'</b>';
    b.onclick=()=>{video.pause();let n=m.steps_shown.findIndex(t=>t>=step);if(n>=0)video.currentTime=(n+.2)/m.fps;};
    jumps.appendChild(b);
  }
  let x=m.after_200;
  el('numbers').innerHTML='抽屉拉开 <b>'+x.drawer_moved_mm+' mm</b>　物品与目标水平偏差 <b>'+Math.hypot(...x.xy_mm).toFixed(1)+' mm</b>　夹爪开度 <b>'+Math.round(x.grip*100)+'%</b>';
  const {source,steps_shown,...proof}=m;el('proof').textContent=JSON.stringify(proof,null,2);frame();
}
data.forEach((x,i)=>{const t=document.createElement('button');t.textContent=names[x.model]+(x.model==='xvla'?' · '+x.seed:x.model==='ora'?(x.mode==='direct'?' · 即时 · 失败':' · 偏移 · 失败'):'');t.onclick=()=>select(i);el('tabs').append(t)});
video.ontimeupdate=frame;video.onseeked=frame;el('speed').onchange=e=>video.playbackRate=Number(e.target.value);
const jumpToCase=()=>select(Math.max(0,data.findIndex(z=>typeof location!=='undefined'&&z.slug===location.hash.slice(1))));
if(typeof window!=='undefined')window.addEventListener('hashchange',jumpToCase);
jumpToCase()
</script></html>"""
for c in cards:
    method=dict(xvla='X-VLA 逐次读取三相机，输出 30 步双臂末端指令。0 号按作者提示，8 号按题库原句。',
                fast='开局看图一次，模型编排 10 次运动。右手保持拉柜、左手再抓放。提供相机定位、接触点、方向和持续握把提示。',
                pear='11 次看图，11 条双臂增量，控制器平滑执行成 266 步。先靠近把手，再单独闭爪。',
                ora='模型根据三机位与状态生成五个动作符号，经原版 FSQ 还原为双臂动作。')[c['model']]
    add=''
    if c['model'] in ('fast','pear'):
        add=dict(raw='只给任务原句、图像、机器人状态和工具接口。',calibrated='含相机标定读数和夹持方向。',fixtures='提供相机测量、夹持方向、柜沿高度与可达点。',landmarks='没有程序示范。',example='使用标定位置、操作提示与 340 号的异景示范。')[c['mode']]
    if c['model']=='ora':
        add=('本段立即执行。' if c['mode']=='direct' else '本段采用五步偏移。')+'YAM 轴向适配，80 次预测，未抓起魔方。'
    if c['model'] in ('fast','pear'):
        pear=c['model']=='pear'
        assert c['seed']==0 and c['steps']==(266 if pear else 258)
        c['stages']=[[55,'右手靠近把手'],[67,'向前移动，保持爪张开'],[86,'单独闭爪握住把手'],[113,'拉开抽屉并持续握住'],[146,'左手到魔方上方'],[164,'垂直下探'],[183,'左爪抓住魔方'],[208,'提起魔方'],[248,'移到抽屉上方']]+([[256,'向下移动 2.7 cm'],[266,'左爪放开魔方']] if pear else [[258,'左爪放开魔方']])
        c['chapters'].update(approach=67,clamp=86,transfer=248)
        c['runtime_s']=339.36 if pear else 224.505
    if c['model']=='ora' and c['mode']=='direct':c['chapters']['early']=50
    c['chapters']=dict(sorted(c['chapters'].items(),key=lambda z:z[1]))
    if c['tuned']:add+='用本场景示范拟合输出层，再重新复位让模型控制。'
    c['description']=method+add
markup=markup.replace('__URL__',sys.argv[2]).replace('__DATA__',json.dumps(cards,ensure_ascii=False).replace('</','<\\/'))
temp=where/'index.html.part'
temp.write_text(markup,encoding='utf8')
temp.replace(where/'index.html')
print('HTML',len(cards),len(markup))
