"""Build the offline viewer from local review receipts. Contains no model tensors."""
from pathlib import Path
import base64,html,json
base=Path(__file__).resolve().parent.parent
private=base/'private'
out=base/'public/cabinet-261216'
out.mkdir(exist_ok=True)
meta={'placement75':'放置纠偏','retry75':'重抓迭代','prevent75':'防推落'}
things={'048':'订书机','047':'鼠标','081':'牌盒','107':'香皂','075':'面包','077':'手机','073':'魔方'}
doc="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>抽屉实验 · 恢复示范核验</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f6f6f2;color:#142724;font:16px/1.65 system-ui,"Microsoft Yahei",sans-serif}
main,nav div{max-width:1050px;margin:auto;padding:18px 22px}h1,h2,h3{line-height:1.3;margin:10px 0}h1{font-size:clamp(24px,4vw,38px)}h2{font-size:25px}
a{color:#036955;text-decoration:none}nav{background:#143f39;position:sticky;top:0;z-index:1}nav a{color:white;font-weight:600;padding:10px 18px 10px 0}nav div{padding-block:12px}
small,.sub{color:#526e65}section{scroll-margin-top:70px;margin-bottom:44px}article{margin:17px 0 28px;padding:14px;border-radius:13px;background:white;border:1px solid #d8dfda}
article h3{font-size:18px;display:flex;gap:5px 25px;flex-wrap:wrap;align-items:baseline}article h3 span{font-size:14px;color:#497265;font-weight:400}
.labels{display:flex;text-align:center;background:#ecf3ed;font-size:14px}.labels b{flex:1;padding:6px 0}p{margin:8px 0}.view{overflow:auto}.frames{min-width:550px}.photo{width:100%;background-repeat:no-repeat}
@media(max-width:650px){main,nav div{padding-inline:12px}body{font-size:14px}article{padding:8px}.frames{min-width:500px}}
</style><main><small>ROBOTWIN　/　PUT OBJECT CABINET　·　261216</small>
<h1>三份槽 2 提示的新增恢复示范</h1>
<p>18 次接管中，17 条最终通过原生判定。逐帧比对 29 条新旧恢复轨迹的三路图像、状态和动作。</p>
<div class="sub">上排为头相机，下排为左腕。帧号从 0 开始，显示执行该动作之前的画面。最后一帧之后的成功由仿真器判定。</div></main>
<nav><div>"""+' '.join(f'<a href="#{k}">{v}</a>' for k,v in meta.items())+'</div></nav><main>'
notes={'placement75':'持物后绕开柜沿、调整位置或完成松爪。223 和 1097 只需修正最后 4 步和 8 步。','retry75':'抓空后重新定位并夹起。964 的新现场未通过，保留之前成功的第 50 步接手版本。','prevent75':'物品尚未滑落时提前退手，重新对准后夹起。70 号在第 43 步提前退开，同场景重抓则从第 100 步开始。'}
for key,title in meta.items():
    data=json.loads((private/f'qa76-{key}.json').read_bytes())
    new=[x for x in data['episodes'] if not x['prior']]
    image=base64.b64encode((private/f'qa76-{key}.jpg').read_bytes()).decode()
    doc+=f"""<section id="{key}"><h2>{title}　新增 {len(new)} 条</h2>
    <p>{notes[key]}</p><div class="sub">恢复池共 {len(data['episodes'])} 条 · {data['totals']['recovery']:,} 个有效监督动作 · 完整记录 {data['recovery_frames']:,} 步</div>
    <style>#{key} .photo{{background-image:url(data:image/jpeg;base64,{image})}}</style>"""
    n=3 if key=='placement75' else 4
    for i,ep in enumerate(new):
        label=things[ep['object'][:3]]
        a,b=ep['start'],ep['end']
        tags=['接管','恢复中','监督末步','终局前'][:n]
        frames=[a,(a+b-1)//2,b-1,ep['length']-1][:n]
        labels=''.join(f'<b>{x} · {y}</b>'for x,y in zip(tags,frames))
        doc+=f"""<article><h3>{ep['seed']}　{label}<span>监督 {a}–{b-1} 步 · 共 {b-a} 步　/　成功于第 {ep['length']} 步</span></h3>
        <div class="view"><div class="frames"><div class="labels">{labels}</div><div class="photo" style="aspect-ratio:{240*n}/388;background-size:{400/n}% auto;background-position:0 {100*i/(len(new)-1):.7f}%"></div></div></div></article>"""
    doc+='</section>'
doc+='</main></html>'
assert doc.count('<article>')==17
(out/'index.html').write_text(doc,encoding='utf-8')
print(out, len(doc))
