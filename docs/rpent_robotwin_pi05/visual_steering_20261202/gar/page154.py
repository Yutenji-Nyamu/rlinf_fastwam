"""Build the full 44k viewer with the existing local styling and 50k loss plot."""
from pathlib import Path
import sys,csv,json
here=Path(__file__).resolve().parent
read=lambda n:json.loads((here/n).read_bytes())
data=read('evidence154.json')['44000']
assert data['common']==192
report={'matched':192,'checkpoint':44000,'groups':{}}
headers=['seed','demo',*map(str,range(5,16)),'case','fast2_drift']
byid={}
for n in range(5,16,2):
    with (here/f'rollouts154-{n}.tsv').open(encoding='utf8')as f:
        for r in csv.DictReader(f,delimiter='\t'):
            byid.setdefault(int(r['seed']),{})[int(r['channel'])]=r
demos={r['seed']for r in read('follow-pool154.json')['rows']if r['stage']=='carry'}
assert len(demos)==34 and len(byid)==192 and all(len(z)==11 for z in byid.values())
rows=[[i,int(i in demos)]+[int(a[n]['steps'])if a[n]['ok']=='True'else -1 for n in range(5,16)]+['',float(a[13]['move50_mm'])]for i,a in sorted(byid.items())]
for k,g in data['conditions'].items():
    report['groups'][k]=dict(n=g['success'],steps=g['steps'],diff={s:{'median':v} for s,v in g['delta'].items()},
                             both={'01':len(g['gain']),'10':len(g['lost'])})
raw=(here/'page153.py').read_text(encoding='utf8')
doc=raw.split("doc=r"+"'"*3,1)[1].split("'"*3,1)[0]
doc=doc.replace('11:56:40','13:53').replace('评测取 44k 权重已经跑完 11 档的 <b>158 个共同初景</b>，每档最终目标为 192 局。','44k 权重的 <b>11 档 × 192 局</b> 已跑齐，含 2,112 条逐步执行记录。').replace('少 53 步','少 52 步').replace('152 对共同成功','183 对共同成功').replace('9.29 cm','8.87 cm').replace('128 / 158','153 / 192').replace('27 局','35 局').replace('}/158','}/192')
left=doc.index('<section id="probe">')
right=doc.index('<details>',left)
doc=doc[:left]+"""<section id="probe"><h2>看清速度、接触与放置</h2>
<p>点初景编号，在下方按同一现场比较 11 种执行。以下物理重放只改变被测试的那段动作。</p>
<div class="sc"><table style="white-space:normal;text-align:left"><thead><tr><th>初景</th><th>实际发生了什么</th><th>改变一处的结果</th></tr></thead><tbody>
<tr><td><button data-id="65">65 · 快速</button></td><td>原速 257 步，快速 1 用 206 步，1.5 用 198 步。强度 2 进场撞飞物品。</td><td>基于快速 1 仅压缩空中前段，接触动作原样保留，198 步完成。</td></tr>
<tr><td><button data-id="61">61 · 小心</button></td><td>原速首次闭合时手物相距 2.3 cm，小心 1 已相距 16.7 cm。</td><td>第 117 步改由恢复教师重抓，第 394 步成功。</td></tr>
<tr><td><button data-id="104">104 · 高抬</button></td><td>高抬 1 松手时水平偏差 1.2 cm，垂直差 32.8 cm。</td><td>只把首次松手改为全开，第 266 步成功。</td></tr>
<tr><td><button data-id="0">0 · 高抬</button></td><td>高抬 2 在偏离中央 15.7 cm 时开始松手。</td><td>直接全开仍失败，重新规划落点后第 308 步成功。</td></tr>
</tbody></table></div><p>16 个快速 2 现场中，只换为强度 1 的左臂动作，首段横移超 6 cm 从 16 局降到 0 局。只换夹爪仍有 15 局越界。下方表中的大数包括物品被弹飞后的移动距离。</p>
""" +doc[right:]
doc=doc.replace('<option value="teacher">','<option value="care">原速成功、小心 1 失败</option><option value="lift">原速成功、高抬 2 失败</option><option value="teacher">')
doc=doc.replace("||f==='teacher'","||f==='care'&&r[2]>0&&r[4]<0||f==='lift'&&r[2]>0&&r[12]<0||f==='teacher'")
doc=doc.replace('String(r[0]).includes(txt)',"(!txt||String(r[0])===txt)")
doc=doc.replace('</script>',"""document.querySelectorAll('button[data-id]').forEach(b=>b.onclick=()=>{$('pick').value=b.dataset.id;$('filter').value='all';cases();$('details').scrollIntoView()})</script>""")
doc=doc.replace('最右列为快速 CFG 2 正式执行时物品的最大水平位移','最右列为快速 CFG 2 正式执行前 50 步物品的最大水平位移')
d=dict(report=report,loss=read('loss153.json'),ctrl=read('cause153.json'),headers=headers,rows=rows)
dest=Path(sys.argv[1])
dest.parent.mkdir(exist_ok=True,parents=True)
dest.write_text(doc.replace('__DATA__',json.dumps(d,separators=(',',':'))),encoding='utf8')
print(len(rows),len(d['ctrl']),dest.stat().st_size)
