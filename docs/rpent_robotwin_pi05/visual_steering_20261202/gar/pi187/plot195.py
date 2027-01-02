"""Render only the public, aggregated 500-step measurements. No connection or model needed."""
from pathlib import Path
from html import escape
import json

ROOT = Path(__file__).resolve().parent
data = json.loads((ROOT/"curve195.json").read_bytes())
grad = json.loads((ROOT/"gradients188.json").read_bytes())
rows, parts = data['step_blocks'], data['segments']
end = rows[-1][0]
ink, grey, teal, blue, orange = "#112e41", "#54687e", "#05756f", "#225ba1", "#b34c24"
titles = ["总损失", "动作", "空间特征", "绝对末端", "双手相对位姿", "空间梯度 / 动作梯度"]
panels = [(0,1,blue), (1,1000,teal), (2,1,blue), (3,100000,teal), (4,1000000,teal), (5,1,orange)]

def draw(start):
    o = ['<svg viewBox="0 0 1140 914" width="1140" height="914" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="π187 训练曲线">',
         '<rect width="1140" height="914" fill="#f5f8fa"/>',
         '<g font-family="Segoe UI, Microsoft YaHei, Noto Sans CJK SC, sans-serif">']
    def label(x,y,s,n=14,c=grey,a="start",weight=400):
        o.append(f'<text x="{x}" y="{y}" font-size="{n}" font-weight="{weight}" fill="{c}" text-anchor="{a}">{escape(str(s))}</text>')
    def path(points,c,sw,alpha=1):
        v = ' '.join(f'{x:.1f},{y:.1f}' for x,y in points)
        o.append(f'<polyline points="{v}" fill="none" stroke="{c}" stroke-width="{sw}" opacity="{alpha}" stroke-linejoin="round"/>')
    def dot(x,y,c,r,note):
        o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{c}"><title>{escape(note)}</title></circle>')
    label(32,42,'π187    /    训练信号',26,ink,weight=700)
    label(1108,41,f'{start/1000:g}k – {end/1000:g}k     ·     双卡 B64',16,ink,'end')
    label(32,74,'细线为每 500 步的均值，粗横线为完整数据段均值。浅色底标出 125k 后的续训。各图纵轴独立。',16)
    for i,mult,c in panels:
        x0 = 22 + (i%2)*556
        y0 = 99 + (i//2)*250
        left, right, top, bottom = x0+78,x0+502,y0+65,y0+193
        x = lambda step: left+(step-start)/(end-start)*(right-left)
        o.append(f'<rect x="{x0}" y="{y0}" width="540" height="235" rx="12" fill="white" stroke="#dee7ed"/>')
        field = titles[i] + ({1:'   × 10³',3:'   × 10⁵',4:'   × 10⁶'}.get(i,''))
        label(x0+20,y0+32,field,17,ink,weight=600)
        if i<5:
            points = [(row[0], row[i+1]*mult) for row in rows if row[0]>=start and row[i+1] is not None]
            bars = [(z['lo'],z['hi'],z['means'][i]*mult) for z in parts if z['hi']>start and z['means'][i] is not None]
            label(x0+512,y0+32,'末段均值  '+f'{bars[-1][2]:.5g}',15,c,'end',600)
        else:
            points = [(z['step'],z['median']['space'][0]) for z in grad if start<=z['step']<=end]
            bars = []
            label(x0+512,y0+32,'最近抽测  '+f'{points[-1][1]:.2f} 倍',15,c,'end',600)
        vals = [v for _,v in points]+[v for _,_,v in bars]
        lo = max(0,min(vals)-.085*(max(vals)-min(vals))) if i<5 else 0
        hi = max(vals)+.085*(max(vals)-min(vals))
        y = lambda v: bottom-(v-lo)/(hi-lo)*(bottom-top)
        a = x(max(start,125000))
        o.append(f'<rect x="{a:.2f}" y="{top}" width="{right-a:.2f}" height="{bottom-top}" fill="#fff1de"/>')
        for v in [hi,(hi+lo)/2,lo]:
            path([(left,y(v)),(right,y(v))],"#dce5eb",1)
            label(left-10,y(v)+4,f'{v:.3g}',12,grey,'end')
        xticks = [0,25000,50000,75000,100000,125000] if start==0 else [50000,75000,100000,125000] if start==50000 else [100000,110000,120000,125000,130000]
        for k in xticks:
            label(x(k),bottom+21,f'{k/1000:g}k',12,grey,'middle')
        if bars:
            path([(x(t),y(v))for t,v in points],c,1.5,.46)
            for lo1,hi1,v in bars:
                path([(x(max(lo1,start))+1,y(v)),(x(hi1)-1,y(v))],c,3)
        else:
            path([(left,y(1)),(right,y(1))],"#a4afb7",1.5)
            label(left+4,y(1)-5,'等于动作',12)
        for t,v in points:
            dot(x(t),y(v),c,3.6 if i==5 else 1.1,f'{t:,} 步   {v/mult:.7g}')
    label(32,873,'总损失取全部更新。分项从 12k 开始，每 100 步取双卡快照，按训练权重计入，均值不与总损失逐点相加。',14)
    label(32,896,'梯度取共享层三个批次的中位数，仅展示实测点。训练损失反映拟合，任务成功还需看独立闭环。',14)
    return ''.join(o+['</g></svg>'])

if __name__=='__main__':
    (ROOT/'curve195.svg').write_bytes((draw(50000)+'\n').encode())
    import sys
    if len(sys.argv)==2:
        body = '''<!doctype html><html lang="zh-CN"><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>π187 训练曲线</title>
<style>body{font:16px system-ui;margin:0;background:#f5f8fa;color:#112e41}main{max-width:1140px;margin:auto}nav{margin:22px 3% 0;display:flex;align-items:center;gap:9px;flex-wrap:wrap}button{color:#194564;background:white;border:1px solid #d8e2e8;border-radius:6px;cursor:pointer;padding:8px 16px;font:inherit}button[aria-pressed=true]{background:#153c57;color:#fff}svg{display:block;width:100%;min-width:815px;height:auto}section{overflow-x:auto}circle:hover{r:5}small{color:#516d82}</style><main><nav>查看区间'''
        for j,k in enumerate([0,50000,100000]):
            body+=f'<button type="button" aria-pressed="{str(j==1).lower()}" onclick="show({j})">'+('全程' if not k else f'{k//1000}k 后')+'</button>'
        body+=' <small>悬停在曲线采样点上查看步数和原始值</small></nav>'
        for j,k in enumerate([0,50000,100000]):
            body+=('<section>' if j==1 else '<section hidden>')+draw(k)+'</section>'
        body+='''</main><script>function show(i){document.querySelectorAll('section').forEach((v,k)=>v.hidden=k!==i);document.querySelectorAll('button').forEach((v,k)=>v.setAttribute('aria-pressed',k===i))}</script></html>'''
        Path(sys.argv[1]).write_bytes(body.encode())
