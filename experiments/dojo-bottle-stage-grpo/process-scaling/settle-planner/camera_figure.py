"""Produce an actual same-layout three-camera contact sheet from the saved JPEG previews."""
import base64
import json
from pathlib import Path
import sys
from PIL import Image,ImageDraw,ImageFont

def plot(here):
    inputs=here/"measure.json"
    if inputs.is_file():
        outdir=here/"public"
        for key,value in json.loads(inputs.read_bytes())["frames"].items():
            (outdir/(key+"-first.jpg")).write_bytes(base64.b64decode(value))
    else:outdir=here
    data={f.name.removesuffix("-first.jpg"):f for f in outdir.glob("g5-*-first.jpg")}
    rows=[(k,label) for k,label in (("g5-base","原版 · 300 步"),("g5-repeat","原版复跑"),("g5-zero","跳过验稳")) if k in data]
    if len(rows)<3:raise ValueError("Three matched first observations are required")
    fonts=[Path("C:/Windows/Fonts/msyh.ttc"),Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")]
    fontpath=next(f for f in fonts if f.is_file())
    font=lambda size:ImageFont.truetype(str(fontpath),size)
    out=Image.new("RGB",(866,66+3*164),"white")
    d=ImageDraw.Draw(out)
    d.text((16,12),"同一开局的第一帧",font=font(23),fill="#182124")
    for j,label in enumerate(("主相机","腕部相机 1","腕部相机 2")):
        d.text((173+j*227,45),label,font=font(13),fill="#52636b")
    for i,(key,label) in enumerate(rows):
        y=68+i*164
        sheet=Image.open(data[key]).convert("RGB")
        d.text((16,y+59),label,font=font(16),fill="#182124")
        for j in range(3):
            view=sheet.crop((j*160,0,(j+1)*160,120)).resize((216,162),Image.Resampling.LANCZOS)
            out.paste(view,(173+j*227,y))
    out.save(outdir/"first-frames.png",optimize=True)
if __name__=="__main__":plot(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
