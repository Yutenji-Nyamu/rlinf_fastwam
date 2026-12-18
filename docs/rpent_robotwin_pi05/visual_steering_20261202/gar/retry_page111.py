"""Build a self-contained inspection page from the exact camera frames and the replay summary."""
from pathlib import Path
import json,base64
root=Path(__file__).resolve().parent
out=root/'images'
notes={
940:('鼠标','头图里鼠标中心已越过左边缘。用左腕看剩下的弧线，估计中心。'),
964:('魔方','魔方被推到远角。垂直手腕够不着，改用前倾 60° 的抓姿。'),
1176:('黑牌盒','夹爪遮住盒面，从外沿金字推回中心。夹持轴相同，手腕转 180° 才能避开碰撞。'),
1008:('面包','这一刻头图和两腕都没看清面包。当前函数没有面包检测器，返回重新观察，尚未实现主动扫视。'),
70:('手机','手臂进入了原搜索区。用开局记下的手机图案，在当前头图重新定位。'),
929:('鼠标','头图左边缘只剩下部分鼠标，左腕能看到更多，按轮廓拟合。'),
1242:('黑牌盒','只看到外沿的部分金字。按文字与盒边的位置估算朝向。'),
1895:('红牌盒','手臂破坏了背景差分。按红色盒面的轮廓估计夹持短边。')}
def url(name):
    ext='jpeg' if name.endswith('jpg') else 'png'
    return 'data:image/'+ext+';base64,'+base64.b64encode((out/name).read_bytes()).decode()

def render():
    records=json.loads((root/'vision111.json').read_bytes())['tests']
    blocks=[]
    for seed,(label,reason) in notes.items():
        r=next(x for x in records if x['seed']==seed)
        step=r['step']
        outcome=f"抬高 {r['lift_mm']/10:.2f} 厘米　·　定位误差 {r['error_mm']:.2f} 毫米" if r['ok'] else '需要换视角　·　未抓取'
        items=[('开局 · 头图',f'scene{seed}-0.jpg'),(f'第一次重抓 · 第 {step} 步头图',f'scene{seed}-{step}.jpg'),('同一时刻 · 左腕',f'wrist{seed}.png')]
        pics=''.join(f'<figure><figcaption>{title}</figcaption><img alt="{seed} {title}" width="320" height="240" src="{url(name)}"></figure>' for title,name in items)
        blocks.append(f'<article id="s{seed}"><header><b>{seed}　{label}</b><strong>{outcome}</strong></header><p>{reason}</p><div>{pics}</div></article>')
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>抽屉 · 8 个重抓现场</title>
<style>
*{box-sizing:border-box}body{max-width:1160px;margin:0 auto;padding:2.5em 1.4em 6em;background:#f7f7f2;color:#152939;font:16px/1.65 system-ui,sans-serif}
h1{font-size:clamp(24px,3vw,36px);margin:0}p{margin:.6em 0 1em}article{background:white;padding:1.35em;border:1px solid #dbe2df;margin:1.4em 0;border-radius:12px}header{display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap}b{font-size:1.35em}strong{color:#116453}#s1008 strong{color:#994500}div{display:grid;gap:.8em;grid-template-columns:repeat(3,minmax(0,1fr))}figure{margin:0}img{width:100%;height:auto;display:block;border-radius:6px}figcaption{font-size:14px;color:#45566a;margin-bottom:.44em}a{color:#145c67;margin-right:1em;text-decoration:underline;text-underline-offset:4px}nav{display:flex;flex-wrap:wrap} @media(max-width:680px){div{grid-template-columns:1fr}article{padding:1em}body{padding:1em}}
</style><body><h1>第一次重抓，8 个现场有 7 个能抓稳</h1>
<p>先看中间，找物品移到了哪里。再看右图，判断腕相机能否补上头图看不到的部分。结果来自接手后的物理回放，要求双指夹住且抬高超过 8 厘米。画面记录接手前的状态，未计整局放置。</p>
<nav>"""+''.join(f'<a href="#s{k}">{k}</a>' for k in notes)+'</nav>'+''.join(blocks)+'</body></html>'

if __name__=='__main__':
    import sys
    Path(sys.argv[1]).write_text(render(),encoding='utf-8')
