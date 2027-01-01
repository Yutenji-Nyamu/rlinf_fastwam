"""Build the per-episode ledger and a separate local contact sheet from frozen controller logs."""
import json,sys,html,statistics as st
from pathlib import Path
q=Path(__file__).resolve().parent
root=Path(sys.argv[1])
d=json.loads((root/'dev192-summary-local.json').read_text('utf8'))
rows=d['rows']
assert len({(a['task'],a['seed']) for a in rows})==len(rows)==240
tasks=['抽屉','交接','提篮','双罐','扫码']
labels=dict(held='均能成功',lost='纯 GAR 成功，协作失败',rules='只有函数成功',unresolved='三方都失败',rescued='协作救回',control='对照')
stages=dict(object_low='物体抬升不足',first_low='第一罐抬升不足',second_low='第二罐抬升不足',below_table='物体跌落',carry_or_release='搬入或释放',handover_or_place='交接或放置',no_lift='首抓未抬起',before_center='搬运未到中线',basket_low='提篮高度不足',lift_or_hold='持罐或提篮',not_near_basket='罐未到篮口',low_can='未稳抓罐',transport_or_release='搬运或放罐',box_up='连盒带起',lost_object='掉落',alignment_or_hold='双持或对准',**{'pass':'成功'})
versions=dict(original='原版',brief='短提示',refine='测距与任务修正',anchor='针对性复测',repeat='追加',production='提篮补测',pivot='落点和对准')
moves={'accept':'接受','direct':'直控','edit':'重画','pick':'回选'}
def display(x):
    return stages.get(x,x)
def line(z,links=False):
    if not z:return '—'
    return ('成功' if z['success']else display(z['stage']))+' / '+str(z['calls'])
def public():
    copy=[]
    for row in rows:
        a={k:v for k,v in row.items() if k not in versions}
        for label in versions:
            if label not in row:continue
            a[label]={k:v for k,v in row[label].items() if k not in ('notes','flags')}
        copy.append(a)
    obj=dict(rows=copy,info=d['info'],pure=d['pure'],bench=d['bench'])
    out=q/'traces192.json'
    out.write_bytes((json.dumps(obj,ensure_ascii=False,separators=(',',':'))+'\n').encode())
    md=['# 100k 同一初景的逐局复测','',
        '逐行读作“判分或末态 / 调用数”。空白项未复测。原版 3/10，后续各版 3/12。成功采用官方判分，失败阶段依据物体和手臂运动归类。分组和编号仅供分析。','',
        '[逐轮决策与物理指标](traces192.json) · [100k 里程碑](milestone192.md) · [改动与选择](iterations192.md)','']
    for i,t in enumerate(tasks):
        md+=['## '+t,'','|初景|原始分组|纯 GAR|函数|原协作|短提示|测距与任务修正|针对性复测|追加|提篮补测|落点和对准|纯 Astra|','|---:|---|---|---|---|---|---|---|---|---|---|---|']
        for r in rows:
            if r['task']!=i or not any(k in r for k in ('brief','refine','anchor','repeat','production','pivot')):continue
            a=r.get('native')
            md.append('|'+'|'.join([str(r['seed']),labels[r['mode']],display(r['autonomous']),display(r['reaction'])]+[line(r.get(k))for k in list(versions)]+[('成功' if a[0]else '失败')+' / '+str(a[1])if a else '—'])+'|')
        md+=['']
    (q/'seeds192.md').write_bytes(('\n'.join(md).rstrip()+'\n').encode())
def site():
    web=root/'results192-site'
    web.mkdir(exist_ok=True)
    head="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>π187 · 同景复盘</title>
<style>body{margin:auto;max-width:1320px;padding:20px;background:#f4f6f4;color:#132e30;font:16px/1.65 system-ui,'Microsoft Yahei',sans-serif}header{position:sticky;top:0;padding:12px 0;background:#f4f6f4;z-index:3}a{color:#08665c;text-underline-offset:.23em}nav a{display:inline-block;padding:4px 10px;background:white;margin:3px}aside,section{background:white;border-radius:10px;padding:18px;margin:12px auto}h1{font-size:26px}h2{font-size:20px}h3{font-size:16px;margin:4px 0}small{color:#576c6e}.ok{color:#007361}.fail{color:#a64227}article{border-top:1px solid #dce5e6;padding:12px 0}details{margin:6px 0}summary{cursor:pointer;line-height:2}section{scroll-margin-top:95px}.img{display:grid;grid-template-columns:1fr 1fr 1fr 1.42fr;gap:3px}img{display:block;max-width:100%;border-radius:4px}li{margin:.35em 0}p{margin:.32em 0 .65em 0}</style><body>"""
    nav='<header><strong>π187　100k</strong>　'+''.join(f'<a href="t{t}.html">{label}</a>　'for t,label in enumerate(tasks))+'</header>'
    def save(path,body):
        (web/path).write_bytes((head+nav+body+'</body></html>').encode())
    for t,label in enumerate(tasks):
        subset=[r for r in rows if r['task']==t and any(k in r for k in ('brief','refine','anchor','repeat','production','pivot'))]
        subset.sort(key=lambda r:(r['seed']!=160,r['mode'],r['seed']))
        blocks=[f'<h1>{label} · {len(subset)} 个复测场景</h1><p>原始 240 局中的定向复测。每组按当轮实测列出，不能跨版本择优计分。点击标题可查看各轮决策。</p>']
        blocks+=['<nav>'+''.join(f'<a href="#s{x["seed"]}">{x["seed"]}</a>'for x in subset)+'</nav>']
        for row in subset:
            s=row['seed']
            k=f'{t}-{s}-pi'
            blocks+=[f'<section id="s{s}"><h2>{label} {s}　{labels[row["mode"]]}</h2><p>纯 GAR　{display(row["autonomous"])}　·　特权函数　{display(row["reaction"])}</p>']
            for tag,name in versions.items():
                if tag not in row:continue
                r=row[tag]
                c='ok'if r['success']else'fail'
                blocks+=[f'<article><h3 class="{c}">{name}　{line(r)} 次　·　{r["steps"]} 步</h3><p>']
                blocks.append(' → '.join(moves[a]+(' '+str(n)+' 步'if n else '')for _,a,n in r['plan']))
                if tag=='repeat' and (t,s)==(2,160):
                    blocks.append('</p><aside>纯 Astra 21 次调用、291 步。协作先用深度修正右手抓点，提起罐子后在篮口短控 22 步，7 次调用、249 步成功。</aside><p>')
                if r['tail']:blocks.append(' → 自主 '+str(r['tail'])+' 步')
                op=' open' if tag=='repeat' and (t,s)==(2,160) else ''
                blocks.append(f'</p><details{op}><summary>逐次决策和动作投影</summary>')
                for j,((start,a,n),note)in enumerate(zip(r['plan'],r['notes'])):
                    blocks.append(f'<p><b>{j+1}　已执行 {start} 步 · {moves[a]} {n} 步</b>　{html.escape(note)}</p>')
                    uri=f'{tag}/{k}/{j}-'
                    if not (web/(uri+'0.png')).exists():continue
                    blocks+=['<div class="img">'+''.join(f'<img loading="lazy" src="{uri}{h}.png" alt="观察 {j+1} 视角 {h+1}">' for h in range(4))+'</div>']
                blocks.append('</details></article>')
            blocks.append('</section>')
        save(f't{t}.html',''.join(blocks))
    save('index.html','<h1>Astra 与 GAR · 同景复盘</h1><p>每次按同样权重、初始场景和首稿重新运行。提篮 160、双罐 75、抽屉 53 和扫码 942 可逐轮看三机位及投影。其余场景保留首轮、第二轮和末轮画面，展开后可读全部决策。</p><aside><h2>先看这几个场景</h2>'+''.join(f'<p><a href="t{t}.html#s{s}">{tasks[t]} {s}　{note}</a></p>'for t,s,note in [(2,160,'7 次调用，先改抓点再修落点'),(3,75,'只校正右手抓点'),(0,53,'落点判断仍有误'),(2,112,'连续搬运'),(2,129,'高抬和急甩'),(1,74,'先处理首抓'),(4,942,'晚观察的代价'),(4,97,'减少过早停顿')])+'</aside>')
if __name__=='__main__':
    site()
    if 'publish'in sys.argv:public()
