"""Render the formal training and evaluation curves from the small published JSON."""
import argparse
import io
import json
from pathlib import Path
from statistics import mean

import pypdfium2 as pdfium
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas


def chart(data, destination, regular, bold):
    pdfmetrics.registerFont(TTFont("cjk", str(regular)))
    pdfmetrics.registerFont(TTFont("cjk-bold", str(bold)))
    stream = io.BytesIO()
    width, height = 800, 480
    c = Canvas(stream, pagesize=(width,height))
    def label(x,y,s,size=10,color="#42515B",align="left",weight=False):
        c.setFont("cjk-bold" if weight else "cjk",size)
        c.setFillColor(HexColor(color))
        fn = {"left":c.drawString, "right":c.drawRightString, "center":c.drawCentredString}[align]
        fn(x,height-y,s)
    def line(points,color,stroke=.8,dash=()):
        if len(points) < 2:return
        c.saveState()
        c.setStrokeColor(HexColor(color));c.setLineWidth(stroke);c.setDash(dash)
        path=c.beginPath();path.moveTo(points[0][0],height-points[0][1])
        for x,y in points[1:]:path.lineTo(x,height-y)
        c.drawPath(path);c.restoreState()
    def point(x,y,color,radius=2.3):
        c.setFillColor(HexColor(color));c.circle(x,height-y,radius,fill=1,stroke=0)
    latest = data["train"][-1]["epoch"]
    xmax = max(50, (latest+9)//10*10)
    left,right = 65,758
    def xpos(epoch):return left+(right-left)*epoch/xmax
    def grid(top,bottom,ticks,low,high,show_x=True):
        def ypos(rate):return bottom-(bottom-top)*(rate-low)/(high-low)
        for tick in ticks:
            y=ypos(tick)
            line([(left,y),(right,y)],"#DDE5E6",.6)
            label(left-11,y+3,f"{tick:.0%}",9,"#65747B","right")
        if show_x:
            for tick in range(0,xmax+1,10):
                label(xpos(tick),bottom+14,str(tick),9,"#65747B","center")
        return ypos
    label(34,30,"Dojo 丢瓶子 · 四阶段 GRPO",19,"#122F37",weight=True)
    label(765,29,data["asof"][:16].replace("T"," ")+"  北京时间",9,"#536770","right")
    label(34,57,"训练采样成功率",13,"#122F37",weight=True)
    label(34,74,"每轮 128 局，带探索噪声",10)
    line([(530,58),(555,58)],"#7EAAA5",1);label(562,61,"逐轮",9)
    line([(617,58),(642,58)],"#00695C",2.6);label(649,61,"最近 5 轮平均",9)
    y=grid(87,205,[0,.1,.2,.3,.4],0,.44)
    train=data["train"]
    coords=[(xpos(row["epoch"]),y(row["successes"]/row["n"])) for row in train]
    line(coords,"#85AAA6",1)
    for xx,yy in coords:point(xx,yy,"#749B97",1.55)
    smooth=[(xpos(train[i]["epoch"]),y(mean(t["successes"]/t["n"] for t in train[i-4:i+1]))) for i in range(4,len(train))]
    line(smooth,"#00695C",2.35)
    point(*coords[-1],"#00695C",3)
    label(34,253,"独立评估成功率",13,"#122F37",weight=True)
    label(34,270,"32 个固定布局，逐步渲染。点上数字是成功局数。",10)
    y=grid(298,403,[0,.25,.5,.75,1],0,1)
    for count,color in [(1,"#B4522A"),(2,"#673F79")]:
        rows=[r for r in data["evaluation"] if r["eval_processes_per_card"]==count]
        ec=[(xpos(r["epoch"]),y(r["successes"]/r["n"])) for r in rows]
        line(ec,color,1.6)
        for row,(xx,yy) in zip(rows,ec):
            point(xx,yy,color,3.6)
            dy=16 if row["epoch"]==2 else -8
            label(xx,yy+dy,str(row["successes"]),10,color,"center",True)
    split=xpos(40)
    line([(split,294),(split,403)],"#A191AD",.7,(2,3))
    label(split,291,"第 40 轮起每卡 2×8",9,"#69477C","center")
    label(right,433,"训练轮次",9,"#65747B","right")
    label(34,459,"原模型为第 0 轮。旧独评每卡建 32 个场景、计分 16 局，第 40 轮起每卡两个进程各评 8 局。",9)
    c.showPage();c.save()
    with pdfium.PdfDocument(stream.getvalue()) as doc:
        doc[0].render(scale=1.8).to_pil().convert("RGB").save(destination,optimize=True)


def page(d, directory):
    t=d["train"][-1];e=d["evaluation"][-1]
    def rows(items):
        return "".join(f'<tr><td>{r["epoch"]}</td><td>{r["successes"]}/{r["n"]}</td><td>{(r["successes"]/r["n"]):.1%}</td><td>{r["bottles"]:.2f}</td></tr>'
                       if r["bottles"] is not None else f'<tr><td>{r["epoch"]}</td><td>{r["successes"]}/{r["n"]}</td><td>{(r["successes"]/r["n"]):.1%}</td><td>—</td></tr>' for r in reversed(items))
    table='<table><thead><tr><th>轮次</th><th>成功局数</th><th>成功率</th><th>平均瓶数 / 4</th></tr></thead><tbody>{}</tbody></table>'
    style="""*{box-sizing:border-box}body{font:16px/1.55 system-ui,'Microsoft YaHei',sans-serif;margin:0;background:#f3f6f5;color:#172d35}main{max-width:930px;margin:auto;padding:28px 20px 55px}h1{font-size:clamp(22px,4vw,32px);margin:0 0 5px}p{margin:5px 0 15px}figure,details{margin:14px 0;background:#fff;border:1px solid #d9e4e1;border-radius:8px;padding:12px}figure img{width:100%;height:auto;display:block}summary{cursor:pointer;font-weight:650;padding:4px 8px}table{width:100%;border-collapse:collapse;text-align:right;max-width:670px;margin:12px auto}th,td{padding:5px 10px;border-bottom:1px solid #e2e9e8;font-variant-numeric:tabular-nums}a{color:#00695c}aside{color:#42575c;font-size:14px}"""
    summary=f'第 {t["epoch"]} 轮训练 {t["successes"]}/{t["n"]}。最近一次独评在第 {e["epoch"]} 轮，{e["successes"]}/{e["n"]}，原模型 {d["evaluation"][0]["successes"]}/{e["n"]}。'
    page=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Dojo 丢瓶子 · 训练与独评</title><style>{style}</style><main><h1>Dojo 丢瓶子的训练与独评</h1><p>{summary}</p><figure><a href="training-eval.png"><img src="training-eval.png" alt="两张图分别展示带噪训练和固定32布局独立评估"></a></figure><p>训练前 10 轮平均 {d["first10_percent"]:.1f}%，最近 10 轮 {d["recent10_percent"]:.1f}%。独评每个成功局相当于 3.125 个百分点。第 40 轮开始采用新并发，图上分开连线。</p><details open><summary>独立评估逐轮成绩</summary>{table.format(rows(d["evaluation"]))}</details><details><summary>训练逐轮成绩（每轮 128 局）</summary>{table.format(rows(d["train"]))}</details><aside>第 10 轮的常规训练指标漏写，从两卡四批逐局记录补得 37/128。<a href="results.json">下载曲线与耗时数据</a></aside></main></html>"""
    (directory/"index.html").write_text(page,encoding="utf-8")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--font",type=Path,default=Path("C:/Windows/Fonts/msyh.ttc"))
    parser.add_argument("--bold-font",type=Path,default=Path("C:/Windows/Fonts/msyhbd.ttc"))
    args=parser.parse_args()
    d=json.loads(args.data.read_bytes())
    args.output.mkdir(parents=True,exist_ok=True)
    chart(d,args.output/"training-eval.png",args.font,args.bold_font)
    page(d,args.output)
    (args.output/"results.json").write_bytes(args.data.read_bytes())
