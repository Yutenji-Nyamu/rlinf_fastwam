"""Publish the first matched five scenes to the existing loopback report. No endpoint access needed."""
from pathlib import Path
import html,json,re,shutil
root=Path(__file__).resolve().parents[6]/'exports/visual-steering-1202'
src=root/'private/astra187/v2'
dest=root/'public/xcurve187/astra';dest.mkdir(exist_ok=True,parents=True)
snapshot=json.loads(Path(__file__).with_name('v2_snapshot.json').read_bytes())
selected=[816,152,129,151,258]
tasks=['抽屉','交接','提篮','双罐','扫码']
items=[]
scores={r['key']:r for r in snapshot['receipts']}
for t,seed in enumerate(selected):
    case=dict(task=tasks[t],seed=seed)
    for side in ('pi','x'):
        key=f'{t}-{seed}-{side}'
        record=scores.get(key,{})
        cases=[]
        for result in sorted((src/key).glob('*/result.json')):
            d=result.parent;data=json.loads(result.read_bytes())
            inp=(d/'input.txt').read_text(encoding='utf8')
            start=int(re.search(r'Executed (\d+) commands',inp)[1])
            version=int(re.search(r'Executed \d+ commands\..+?Draft v(\d+)',inp)[1])
            display=key+'-'+data['input_sha'][:12]
            for j in range(4):
                img=dest/f'{display}-{j}.png'
                if not img.exists():shutil.copyfile(d/f'{j}.png',img)
            cases.append(dict(start=start,version=version,prefix=display,actual=data['input_sha']in record.get('inputs',[]),
                              round=record.get('inputs',[]).index(data['input_sha'])+1 if data['input_sha']in record.get('inputs',[]) else None,
                              crossings=re.search(r'Crossings left/right (.+?)\.\s*(?:\n|$)',inp)[1] if 'Crossings left/right' in inp else None,
                              **{k:data[k]for k in ('edits','decision','style','note','seconds')}))
        case[side]=dict(score={k:record.get(k)for k in ('success','stable','calls','seconds','steps')},
                        views=sorted(cases,key=lambda x:(not x['actual'],x['start'],x['version'])))
    items.append(case)
view=r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Astra × GAR · 五题同景审阅</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;max-width:1340px;background:#f4f5f2;color:#172928;font:16px/1.6 system-ui,"Microsoft YaHei",sans-serif;padding:2.4vw}
a,small{color:#176760;font-weight:600}small{font-family:monospace;font-size:14px}header,.row,nav,.tabs{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
h1{font-size:clamp(24px,3vw,36px);margin:18px 0 2px}p{margin:4px 0 12px}nav,.tabs{justify-content:flex-start}nav{margin:22px 0 14px}button{border:1px solid #d1dbd8;border-radius:9px;padding:7px 14px;background:#fff;color:#193f38;font:inherit;cursor:pointer}button.on{color:white;background:#175952;border-color:#175952}button:hover{box-shadow:0 0 0 2px #90b1aa}main{display:grid;grid-template-columns:1fr 1fr;gap:15px;margin-top:13px}article,aside{background:white;border:1px solid #d6dfdc;border-radius:15px;padding:16px;min-width:0}aside{background:#edf2ef;font-size:15px;margin:15px 0}h2{font-size:22px;margin:0}
.tag,em{font-size:14px;font-style:normal;font-weight:600}.tag{color:#145e52;background:#d9efe7;border-radius:6px;padding:1px 8px}.edit{color:#933703;background:#ffecdb}.quiet{color:#556962;font-size:14px}.tabs{margin:10px 0 5px}.tabs button{font-size:14px;padding:4px 9px}label{font-size:13px;font-weight:500}
img{width:100%;height:auto;display:block;border-radius:8px}.media{display:grid;gap:7px;grid-template-columns:repeat(3,1fr);text-align:center;color:#56716a;font-size:13px;margin:8px 0}.call{padding-top:5px;margin-bottom:7px}summary{cursor:pointer;font-weight:600;color:#175952}table{width:100%;font-size:14px;border-collapse:collapse}td,th{text-align:left;padding:4px 3px;border-bottom:1px solid #e3e9e5}td:last-child{font-variant-numeric:tabular-nums}th{font-weight:600}.stat{font-weight:600;color:#237061}footer{margin-top:14px;color:#556962;font-size:14px}@media(max-width:800px){main{grid-template-columns:1fr}body{padding:14px}article{padding:12px}nav button{padding:4px 8px;font-size:14px}}
</style>
<header><small>GAR / ASTRA　·　V2　/　双基座配对</small><a href="../">X186 损失曲线 ↗</a></header>
<h1>Astra 接受了哪一段，又想改哪里？</h1>
<p>五题各取同一个初景。先看叠加路线，再看 Astra 的理由和目标。两个基座的审阅进度可以不同。</p>
<nav id="tasks"></nav><div id="explain"></div>
<div class="quiet"><b style="color:#a8580e">橙色左手</b>　<b style="color:#068694">青色右手</b>　每隔 20 步标点，C 闭合，O 张开。轨迹是尚未执行的计划。</div>
<main><article id="pi"></article><article id="x"></article></main>
<footer>首段基于同一组三机位，后续只用本侧真实观测。离线预审不计成败。任务结束后以官方判分和静置 200 个物理小步复核结果为准。<br>决策计时只含 Astra 调用。更新于 __TIME__。</footer>
<script>
const rows=__DATA__, $=s=>document.getElementById(s),clean=t=>String(t).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const guide=['两边原本就能成功。π 两次都接受。X 的第二段重画三次，左爪最后计划在第 96 步松开、第 158 步再闭合。实际第 96 步已成功，之后的动作没有执行。','两份草稿第一段就被指出左手偏右。展开目标表可见两边选择的修正时刻不同。','两边都想纠正右手高举和翻腕。该轨迹的旧版本在原生执行下都曾成功，是检验过度干预的例子。','查看第二段时，先看左侧罐是否已经放入，再核对右手的移动和释放。','观察右腕图，检查物品是否仍然跟手。两边可能在不同步数结束。'];
const styles={keep:'沿用',normal:'原速',fast:'快速',careful:'小心',lift_high:'高举'};
const field={xyz:'位置 · 米',rotation:'旋转 · 度',opening:'开度'};
function panel(i,k,n){let r=rows[i][k],a=r.views[n],s=r.score;
let flag=s.success==null?'终局待核':(s.success?'官方成功':'官方失败')+' · '+s.steps+'步 · '+s.calls+' 次审阅 '+s.seconds.toFixed(1)+' 秒 · '+(s.stable?'静置仍成功':'静置未通过');
let head='<div class="row"><h2>'+(k=='pi'?'π182 · 180k':'X186 · 50k')+'</h2><span class="quiet">'+flag+'</span></div>';
let tabs=r.views.map((q,j)=>'<button class="'+(n===j?'on':'')+'" onclick="panel('+i+',\''+k+'\','+j+')">'+(q.actual?'第 '+q.round+' 轮 · ':'预审 · ')+(q.start?'已走 '+q.start+' 步':'首段')+(q.version>1?' · 重画 '+(q.version-1):'')+'</button>').join('');
if(!a){$(k).innerHTML=head+'等待首份判定';return}
let photo=j=>'<a href="'+a.prefix+'-'+j+'.png" target="_blank"><img src="'+a.prefix+'-'+j+'.png" alt="现场图 '+j+'"></a>';
let body=photo(3)+'<div class="media">'+[0,1,2].map((j)=>'<div>'+photo(j)+['头相机','左腕','右腕'][j]+'</div>').join('')+'</div>';
let crossing=q=>q.map(x=>x[0]+'步'+(x[1]==='C'?'闭':'开')).join('、')||'维持';
if(a.crossings){let c=JSON.parse(a.crossings);body+='<div class="quiet">夹爪计划　左 '+crossing(c[0])+'　右 '+crossing(c[1])+'</div>'}
if(i===0&&k==='x'&&a.round===5)body+='<aside>第 4 轮要求左爪第 90 步松开，重画后仍是第 96 步。其余 8 项要求都在第 96 步以后，任务提前完成。</aside>';
let edit=a.decision==='edit',targets=a.edits.map(z=>'<tr><td>'+z.slot+'</td><td>'+(z.arm==='left'?'左':'右')+'</td><td>'+field[z.target]+'</td><td>'+z.values.map(Number).join('　')+'</td></tr>').join('');
let decision='<div class="row call"><span class="tag '+(edit?'edit':'')+'">'+(edit?'修改 · '+a.edits.length+' 项':'接受草稿')+'</span><span class="quiet">'+(a.actual?'现场回执':'预审回执')+'　'+styles[a.style]+'　'+a.seconds.toFixed(1)+' 秒</span></div><p>'+clean(a.note)+'</p>';
if(targets)decision+='<details open><summary>目标明细</summary><table><tr><th>段内步</th><th>手</th><th>约束</th><th>数值</th></tr>'+targets+'</table><label>位置 x / y / z　旋转 俯仰 / 偏航 / 滚转　开度 0 闭 1 开</label></details>';
$(k).innerHTML=head+'<div class="tabs">'+tabs+'</div>'+body+decision}
function show(i){$('tasks').innerHTML=rows.map((r,j)=>'<button class="'+(i===j?'on':'')+'" onclick="show('+j+')">'+r.task+' '+r.seed+'</button>').join('');$('explain').innerHTML='<aside>'+guide[i]+'</aside>';panel(i,'pi',0);panel(i,'x',0);history.replaceState({},'','#'+i)}
show(Math.min(4,Math.max(0,parseInt(location.hash.slice(1))||0)));
</script></html>'''
out=view.replace('__DATA__',json.dumps(items,ensure_ascii=False).replace('</','<\\/')).replace('__TIME__',snapshot['server'])
(dest/'index.tmp').write_text(out,encoding='utf8')
(dest/'index.tmp').replace(dest/'index.html')
print(dest,[len(item[k]['views'])for item in items for k in ('pi','x')])
