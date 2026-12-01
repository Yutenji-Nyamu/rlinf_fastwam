"""Plot matched-budget independent evaluations for the historical Dojo GRPO runs."""
import json
from pathlib import Path

import pypdfium2 as pdfium
from reportlab.graphics import renderPDF
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Drawing, Line, String
from reportlab.graphics.widgets.markers import makeMarker
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont


def render(previous, current, output):
    pdfmetrics.registerFont(TTFont("zh", "C:/Windows/Fonts/msyh.ttc"))
    old = previous["past"]
    runs = [
        ("二元终局 · 128", "#657988", sorted((int(r)*128,n) for r,n in old["terminal"].items())),
        ("逐瓶等额 · 128", "#ae6537", sorted((int(r)*128,v[0]) for r,v in old["quarter"].items())),
        ("官方分整局给奖 · 128","#9e818a",sorted((int(r)*128,v[0]) for r,v in old["official_whole"].items())),
        ("阶段分开给奖 · 128","#6351aa",[(v["round"]*128,v["success"]) for v in previous["evals"]]),
        ("阶段分开给奖 · 256","#007b74",[(v["round"]*256,v["success"]) for v in current["eval"]]),
    ]
    picture = Drawing(830,350)
    text = lambda x,y,s,n=10: picture.add(String(x,y,s,fontName="zh",fontSize=n,fillColor=HexColor("#213c45")))
    text(25,320,"Dojo 丢瓶子 · 同样采样局数下的独评结果",18)
    text(25,298,"每个点评 32 局。横轴统一换算成训练采样总局数。",11)
    for idx,(name,color,_) in enumerate(runs):
        x = 45 + idx*158
        picture.add(Line(x,268,x+15,268,strokeColor=HexColor(color),strokeWidth=2.5))
        text(x+19,265,name,9)
    plot = LinePlot()
    plot.x,plot.y,plot.width,plot.height = 55,55,737,188
    plot.data = [data for _,_,data in runs]
    plot.xValueAxis.valueMin=0
    plot.xValueAxis.valueMax=12000
    plot.xValueAxis.valueSteps=[0,2560,5120,7680,10240,11520]
    plot.yValueAxis.valueMin=0
    plot.yValueAxis.valueMax=32
    plot.yValueAxis.valueStep=8
    plot.yValueAxis.visibleGrid=True
    plot.yValueAxis.gridStrokeColor=HexColor("#dbe3e2")
    plot.yValueAxis.gridStrokeWidth=.5
    for axis in (plot.xValueAxis,plot.yValueAxis):
        axis.labels.fontName="zh"
        axis.labels.fontSize=9
        axis.strokeColor=HexColor("#849698")
    for idx,(_,color,_) in enumerate(runs):
        plot.lines[idx].strokeColor=HexColor(color)
        plot.lines[idx].strokeWidth=2.5 if idx==4 else 1.2
        dot=makeMarker("FilledCircle")
        dot.size=4.7 if idx==4 else 3.6
        dot.fillColor=HexColor(color)
        dot.strokeColor=HexColor(color)
        plot.lines[idx].symbol=dot
    picture.add(plot)
    text(25,247,"成功局数")
    text(360,17,"累计训练采样局数")
    pdf=pdfium.PdfDocument(renderPDF.drawToString(picture))
    pdf[0].render(scale=1.65).to_pil().convert("RGB").save(output)


if __name__ == "__main__":
    here=Path(__file__).resolve().parent
    public_history=here.parent.parent/"baseline-review/metrics.json"
    history=public_history if public_history.is_file() else here.parent.parent/"baseline-review-1130/public/metrics.json"
    previous=json.loads(history.read_bytes())
    current=json.loads((here/"learning.json").read_bytes())
    render(previous,current,here/"same-budget.png")

