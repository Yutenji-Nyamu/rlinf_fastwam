"""Local and offline viewer for the 25 paired videos and timed action plans."""
import json,sys
from pathlib import Path
here=Path(__file__).resolve().parent

def make(site,forecast):
    page=(here/'viewer148.html').read_text(encoding='utf8')
    pairs=json.loads((here/'pairs148.json').read_bytes())
    timeline=json.loads(forecast.read_bytes())
    assert len(timeline)==len(pairs)==25
    for x in pairs:
        x['starts']=[[c['start']for c in side]for side in timeline[x['id']]]
    def change(old,new):
        nonlocal page
        assert old in page,old
        page=page.replace(old,new)
    change('主相机逐步对照','下一段动作与实际轨迹')
    change('只画实测轨迹与实际发出的引导','虚线取自每次模型输出的 50 步关节目标')
    change('蓝线 自主左手　绿线 反应式左手　橙线 物体','橙线 物体')
    change('<video playsinline','''<div class="key149"><span><i></i>实线 · 左手已经走过</span><span><i class="forecast"></i>虚线 · 双手接下来要走</span><span>○ 计划终点</span></div>
<video playsinline''')
    change('</style>','''.key149{display:flex;gap:6px 20px;flex-wrap:wrap;align-items:center;font-size:13px;justify-content:center;margin:0 0 5px;color:#244859}.key149 i{display:inline-block;border-top:3px solid #007e8d;width:32px;vertical-align:middle;margin-right:6px}.key149 i.forecast{border-top-style:dashed}#sideL,#sideR{min-width:0;flex:1;text-align:center;font-variant-numeric:tabular-nums}#sideL{color:#085f89}#sideR{color:#006245}.captions{flex-wrap:nowrap}.controls{gap:6px}#legend{margin:5px 0}#cases{max-height:73vh}button:disabled{opacity:.55;cursor:default}
@media(max-width:800px){.key149{font-size:11px;gap:5px 8px}.key149 i{width:21px}.captions{font-size:13px}.captions small{font-size:11px}.controls button{padding:4px 7px}.controls a{margin-left:0}h1{font-size:20px}}
</style>''')
    change('<button id="full">','<button id="prevPlan">上一段</button><button id="nextPlan">下一段</button><button id="full">')
    change('第 0 帧为初景，每执行一个动作取一帧。','每次推理生成 50 步。虚线随执行缩短，重新观察时立即更换。粗线为左手，细线为右手。')
    change('let t=x.focus;refresh(t);','let t=x.kind==="release"?Math.max(0,x.starts[1].filter(s=>s<x.focus).at(-1)||0):x.focus;refresh(t);')
    change('x.focus-(x.kind==="release"?13:26)','x.focus-(x.kind==="release"?45:26)')
    change('$("legend").hidden=!marked;', '$("legend").hidden=!marked;document.querySelector(".key149").style.visibility=marked?"visible":"hidden";')
    change('+" 步"+(n>=u?', '+" 步"+(n<u&&marked?planText(current.starts[i],n):"")+(n>=u?')
    change('function refresh(t)', '''function planText(starts,t){const s=starts.findLast(k=>k<=t);return "　计划 "+(s+1)+"–"+(s+50)}
function jumpPlan(delta){
 const n=+$("bar").value,starts=[...new Set(current.starts.flat())].sort((a,b)=>a-b);
 const x=delta>0?(starts.find(t=>t>n)??+$("bar").max):(starts.findLast(t=>t<n)??0);
 critical=false;$("focusAt").classList.remove("on");go(x)
}
$("nextPlan").onclick=()=>jumpPlan(1);$("prevPlan").onclick=()=>jumpPlan(-1);
function refresh(t)''')
    change('__DATA__',json.dumps(pairs,ensure_ascii=False))
    (site/'index.html').write_text(page,encoding='utf8')
    return pairs

if __name__=='__main__':make(Path(sys.argv[1]),Path(sys.argv[2]))
