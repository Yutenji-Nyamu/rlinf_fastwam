"""Show the three observed cameras for a matched layout, plus a magnified pixel difference."""
import base64
import json
from pathlib import Path
import sys
from PIL import Image, ImageChops, ImageDraw, ImageFont

def plot(root):
    out=root
    if (root/"measure.json").exists():
        out=root/"public";out.mkdir(exist_ok=True)
        frames=json.loads((root/"measure.json").read_bytes())["frames"]
        for key in ("g5-repeat","g5-fast10"):
            (out/(key+".jpg")).write_bytes(base64.b64decode(frames[key]))
    fonts=(Path("C:/Windows/Fonts/msyh.ttc"),Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"))
    path=next((f for f in fonts if f.exists()),None)
    def font(size):return ImageFont.truetype(str(path),size) if path else ImageFont.load_default()
    original=Image.open(out/"g5-repeat.jpg").convert("RGB")
    fast=Image.open(out/"g5-fast10.jpg").convert("RGB")
    diff=ImageChops.difference(original,fast).point(lambda value:min(255,value*6))
    canvas=Image.new("RGB",(850,555),"white")
    draw=ImageDraw.Draw(canvas)
    draw.text((16,9),"同一布局 · 模型第一次看到的画面",font=font(22),fill="#1f2933")
    for i,title in enumerate(("主相机","左腕","右腕")):
        draw.text((165+i*224,44),title,font=font(14),fill="#516372")
    for row,(title,sheet) in enumerate((("预热 40 次",original),("预热 10 次",fast),("像素差 ×6",diff))):
        y=67+row*161
        draw.text((15,y+65),title,font=font(17),fill="#1f2933")
        for i in range(3):
            cell=sheet.crop((i*160,0,(i+1)*160,120)).resize((212,159),Image.Resampling.LANCZOS)
            canvas.paste(cell,(164+i*224,y))
    canvas.save(out/"first-frames.png",optimize=True)

if __name__=="__main__":
    plot(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
