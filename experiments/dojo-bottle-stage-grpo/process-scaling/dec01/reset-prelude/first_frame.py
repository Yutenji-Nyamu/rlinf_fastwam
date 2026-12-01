"""Export one same-layout example from the simulation recordings for the short report."""
import base64
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def panel(root, gpu=5, layout=102):
    views={}
    for arm in ("base", "repeat", "three"):
        path=root/f"gpu{gpu}"/f"g{gpu}-{arm}"/"worker"/f"layout-{layout}.npz"
        with np.load(path,allow_pickle=False) as arrays:
            views[arm]=[arrays["head"][0], *arrays["wrists"][0]]
    height,width=views["base"][0].shape[:2]
    scale=min(1,280/width)
    tile=(round(width*scale),round(height*scale))
    w,h=tile
    board=Image.new("RGB",(3*w+134,3*h+44),"white")
    draw=ImageDraw.Draw(board)
    try:
        font=ImageFont.truetype("DejaVuSans.ttf",16)
    except OSError:
        font=ImageFont.load_default()
    for i,name in enumerate(("Main camera","Wrist 1","Wrist 2")):
        draw.text((134+i*w,12),name,font=font,fill="black")
    for row,(arm,label) in enumerate((("base","10 draws"),("repeat","10 repeat"),("three","3 draws"))):
        y=40+row*h
        draw.text((8,y+h//2-12),label,font=font,fill="black")
        for i,frame in enumerate(views[arm]):
            if frame.shape[-1]!=3 or frame.dtype!=np.uint8:
                raise ValueError(f"Expected HWC uint8 RGB; saw {frame.shape}, {frame.dtype}")
            board.paste(Image.fromarray(frame).resize(tile,Image.Resampling.LANCZOS),(134+i*w,y))
    buf=BytesIO()
    board.save(buf,format="PNG")
    return buf.getvalue()


if __name__=="__main__":
    data=panel(Path.home()/"deployment-20261201/dojo-reset-prelude56")
    print(json.dumps(dict(png=base64.b64encode(data).decode("ascii"))))
