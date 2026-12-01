"""Export the matched input frames at the largest observed frozen-policy action difference."""
import base64
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def read_views(root, gpu, variant):
    path=root/f"gpu{gpu}"/f"g{gpu}-{variant}"/"worker/layout-102.npz"
    with np.load(path,allow_pickle=False) as data:
        return [data["head"][0],*data["wrists"][0]]


def measure(a,b):
    return [np.abs(x.astype(np.int16)-y.astype(np.int16)) for x,y in zip(a,b)]


if __name__=="__main__":
    root=Path.home()/"deployment-20261201/dojo-pose-sync56"
    original=read_views(root,6,"base")
    trial=read_views(root,6,"end")
    original_other_card=read_views(root,5,"base")
    changed,repeat=measure(original,trial),measure(original,original_other_card)
    width,height=240,180
    board=Image.new("RGB",(195+3*width,67+4*(height+5)),"white")
    drawer=ImageDraw.Draw(board)
    font=ImageFont.truetype("DejaVuSans.ttf",14)
    drawer.text((9,6),"Layout 102, action 200, lane 1/8",font=font,fill="black")
    for i,name in enumerate(("Head camera","Left wrist","Right wrist")):
        drawer.text((195+i*width,40),name,font=font,fill="black")
    for row,(name,items) in enumerate((("Every substep",original),("End of action",trial),
                ("Difference x8",changed),("Baseline repeat diff x8",repeat))):
        top=66+row*(height+5)
        drawer.text((8,top+height//2-9),name,font=font,fill="black")
        for i,item in enumerate(items):
            pixels=np.uint8(np.clip(8*item,0,255)) if row>=2 else item
            img=Image.fromarray(pixels)
            img.thumbnail((width,height))
            board.paste(img,(195+i*width+(width-img.width)//2,top+(height-img.height)//2))
    out=BytesIO()
    board.save(out,format="PNG")
    print(json.dumps(dict(png=base64.b64encode(out.getvalue()).decode(),
                         changed_mae=[float(a.mean()) for a in changed],repeat_mae=[float(a.mean()) for a in repeat])))

