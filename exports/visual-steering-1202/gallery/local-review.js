const id = key => document.getElementById(key);
const esc = value => String(value ?? '').replace(/[&<>"']/g, c =>
  ({'&':'&amp;', '<':'&lt;', '>':'&gt;', '"':'&quot;', "'":'&#39;'}[c]));
const params = new URLSearchParams(location.search);
const titles = {expert:'专家示教', natural:'新采成功', recovered:'失败后恢复', failed:'原始失败'};
let source = '', imageMode = 'marked', current, tasks = [], loadId = 0;

function pointSummary(points) {
  return points.map(p => {
    const arm = p.arm === 'left' ? '左臂' : '右臂';
    const symbol = ['source','grasp','contact'].includes(p.kind) ? '●' : '＋';
    return '<span class="arm-chip"><span class="arm-swatch '+(p.arm==='left'?'left-arm':'right-arm')+'">'+symbol+'</span>'+arm+(p.outside_image?' · 画外':'')+'</span>';
  }).join('');
}
function render() {
  if (!current) return;
  id('content').innerHTML = current.episodes.map(e => {
    const name = source==='expert' ? '轨迹 '+(e.episode+1) : 'Seed '+e.seed;
    const proof = e.prefix==null ? '' : ' · 原前缀 '+e.prefix+' 帧，恢复动作 '+e.teacher_frames+' 帧';
    const issued = e.commands_with_target==null ? '' : '<p>实际下达 '+e.commands+' 段指令，'+e.commands_with_source+' 段含操作圆点，'+e.commands_with_target+' 段含目的十字。</p>';
    const figures = e.samples.map(f => {
      const stage = e.segments[f.segment];
      const points = f.guidance?.event_points || [];
      const path = (source==='expert'?'images/':'')+(f.images[imageMode] || f.images.raw);
      return '<figure><img loading="lazy" decoding="async" width="640" height="480" src="'+esc(path)+'" alt="'+esc(current.title)+' 第 '+f.frame+' 帧"><figcaption><b>第 '+f.frame+' 帧</b> · '+esc(stage.semantic_phase)+(f.origin?' · '+esc(f.origin):'')+(f.boundary_note?' · '+esc(f.boundary_note):'')+'</figcaption><div>'+esc(f.instruction||stage.instruction)+'</div><details><summary>查看点、状态和动作</summary>'+pointSummary(points)+'<pre>'+esc(JSON.stringify({points,state14:f.state14,action14:f.action14},null,2))+'</pre></details></figure>';
    }).join('');
    return '<section class="episode" id="seed-'+esc(e.seed??e.episode)+'"><h2>'+esc(name)+' <span class="muted">'+e.frames+' 帧'+proof+(e.reason?' · '+esc(e.reason):'')+'</span></h2><p class="task-goal">'+esc(e.original_instruction)+'</p>'+issued+'<div class="frames">'+figures+'</div></section>';
  }).join('');
  ['raw','marked'].forEach(name=>id(name).setAttribute('aria-pressed',String(name===imageMode)));
}
function loadTask(task) {
  const selected = tasks.find(t=>t.task===task) || tasks[0];
  if (!selected) {id('content').textContent='暂无已复核样例';return;}
  const index = tasks.indexOf(selected), seq = ++loadId;
  id('tasks').value=selected.task;
  id('prev').disabled=index===0;id('next').disabled=index===tasks.length-1;
  id('page').textContent=(index+1)+' / '+tasks.length;
  id('status').textContent='读取本地轨迹…';id('content').replaceChildren();current=null;
  const script=document.createElement('script');
  script.src='review-data/'+source+'-'+encodeURIComponent(selected.task)+'.js';
  script.onload=()=>{
    script.remove();if(seq!==loadId)return;
    current=window.robotTrajectories[source+'/'+selected.task];
    const note=source==='expert'?'首条、执行差异与固定随机抽样':source==='failed'?'真实执行，按当时的在线指令叠点，保留失败原因与介入帧':'从已完成回合按任务抽样';
    id('status').textContent=titles[source]+' · '+current.title+' · '+current.episodes.length+' 条 · '+note;
    render();const newUrl=new URL(location.href);newUrl.searchParams.set('source',source);newUrl.searchParams.set('task',selected.task);
    history.replaceState(null,'',newUrl.href);
    if(location.hash.startsWith('#seed-'))document.getElementById(location.hash.slice(1))?.scrollIntoView();
  };
  script.onerror=()=>{script.remove();if(seq===loadId)id('status').textContent='无法读取这份本地轨迹';};
  document.head.append(script);
}
function setSource(key, requested) {
  const preferred=requested || id('tasks').value;source=key;tasks=window.robotCatalog[key];
  id('marked').textContent=source==='failed'?'当时的指令点':'标记图';
  document.querySelectorAll('[data-source]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.source===source)));
  id('tasks').innerHTML=tasks.map(t=>'<option value="'+esc(t.task)+'">'+esc(t.title)+' · '+esc(t.task)+'</option>').join('');
  loadTask(preferred);
}
document.querySelectorAll('[data-source]').forEach(b=>b.onclick=()=>setSource(b.dataset.source));
id('tasks').onchange=()=>loadTask(id('tasks').value);
for(const [name,delta] of [['prev',-1],['next',1]])id(name).onclick=()=>loadTask(tasks[tasks.findIndex(t=>t.task===id('tasks').value)+delta].task);
for(const view of ['raw','marked'])id(view).onclick=()=>{imageMode=view;render();};
const first=params.get('source') || (params.has('task')?'expert':'natural');
window.robotTrajectories={};
setSource(Object.hasOwn(titles,first)?first:'natural',params.get('task'));
