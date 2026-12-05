const select=document.getElementById('tasks'), content=document.getElementById('content');
let catalog=[], current=null, mode='marked', token=0;
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function pointLabels(points){return points.length?points.map(p=>`<span class="arm-chip"><span class="arm-swatch ${p.arm==='left'?'left-arm':'right-arm'}">${['source','grasp','contact'].includes(p.kind)?'●':'＋'}</span>${p.arm==='left'?'左臂':'右臂'} · ${['source','grasp','contact'].includes(p.kind)?'待抓／接触':'目标'}${p.outside_image?'（画外）':''}</span>`).join(''):'<span class="muted">本帧无待执行点；动作由当前细指令指定</span>';}
function render(){
 if(!current)return;
 content.innerHTML=current.episodes.map(e=>`<section class="episode"><h2>轨迹 ${e.episode+1} <span class="muted">${esc(e.reason)} · ${e.frames} 帧${e.goal_reviewed?'':' · 待复核'}</span></h2><p class="task-goal">${esc(e.original_instruction)}</p><div class="frames">${e.samples.map(f=>{
 const s=e.segments[f.segment],outside=f.guidance.event_points.filter(p=>p.outside_image);return `<figure><img loading="lazy" decoding="async" width="640" height="480" src="images/${esc(f.images[mode])}?v=${esc(e.label_sha256.slice(0,12))}" alt="${esc(current.title)} 轨迹${e.episode+1} 第${f.frame}帧 ${mode==='marked'?'标记':'原图'}"><figcaption>第 ${f.frame} 帧 · ${esc(s.semantic_phase)}${f.boundary_note?' · '+esc(f.boundary_note):''}${outside.length?' · 点在画外':''}</figcaption><div class="point-labels">${pointLabels(f.guidance.event_points)}</div><div>${esc(f.instruction||s.instruction)}</div><details><summary>点来源与状态／动作</summary><pre>${esc(JSON.stringify({points:f.guidance.event_points,state14:f.state14,action14:f.action14},null,2))}</pre></details></figure>`}).join('')}</div></section>`).join('');
 document.querySelectorAll('.episode img').forEach(img=>img.onerror=()=>{img.alt+='（图片读取失败）';});
 for(const id of ['raw','marked'])document.getElementById(id).setAttribute('aria-pressed',String(mode===id));
}
async function load(task){
 const request=++token, index=catalog.findIndex(t=>t.task===task);select.value=task;
 document.getElementById('page').textContent=`${index+1} / ${catalog.length}`;
 document.getElementById('prev').disabled=index===0;document.getElementById('next').disabled=index===catalog.length-1;
 document.getElementById('status').textContent='读取本地样例…';
 try{const r=await fetch(`tasks/${encodeURIComponent(task)}.json`,{cache:'no-store'});if(!r.ok)throw Error(r.status);const data=await r.json();if(request!==token)return;current=data;render();document.getElementById('status').textContent=`${data.title} · 每任务3条；首条、执行差异与固定随机抽样。快照 ${data.snapshot} · 高层目标修订 ${data.episodes.filter(e=>e.visual_review_version==='task_goal_v4').length}/3`;history.replaceState(null,'',`?task=${encodeURIComponent(task)}`);}catch(e){document.getElementById('status').textContent=`读取失败：${e.message}`;}
}
select.onchange=()=>load(select.value);for(const [id,delta] of [['prev',-1],['next',1]])document.getElementById(id).onclick=()=>{const i=catalog.findIndex(t=>t.task===select.value)+delta;if(catalog[i]){load(catalog[i].task);window.scrollTo(0,0);}};
for(const id of ['raw','marked'])document.getElementById(id).onclick=()=>{mode=id;render();};
fetch('catalog.json').then(r=>r.json()).then(data=>{catalog=data;select.innerHTML=data.map(t=>`<option value="${esc(t.task)}">${esc(t.title)} · ${esc(t.task)}</option>`).join('');const requested=new URLSearchParams(location.search).get('task');load(data.some(t=>t.task===requested)?requested:'adjust_bottle');}).catch(e=>{document.getElementById('status').textContent='请通过本地HTTP地址打开此页：'+e.message;});
