"""Show actual recovery states and the corresponding exported training images."""
import json, shutil, tarfile
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
b=Path(__file__).resolve().parents[1];root=b/'private/recovery-reading-1203'
root.mkdir(exist_ok=True)
with tarfile.open(b/'private/recovery-reading-1203.tar') as archive:
    for item in archive:
        target=root/item.name
        assert item.isfile() and target.resolve().is_relative_to(root.resolve())
        target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(archive.extractfile(item).read())
for name in ['recovery-example-1203.json','recovery-loader.json']:
    shutil.copyfile(root/name,b/'public'/name)
record=json.loads((root/'recovery-example-1203.json').read_text())
font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',24)
small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',21)
canvas=Image.new('RGB',(1520,930),'white');draw=ImageDraw.Draw(canvas)
draw.text((20,15),'Controlled drop -> Codex-written program -> successful recovery',font=font,fill='black')
draw.text((20,50),'Top: actual states. Bottom: exported teacher-only training images.',font=small,fill='#444444')
top=[('Before controlled release','before-controlled-perturbation-head.png'),
     ('After release: recovery starts','replay-entry-head.png'),
     ('Final native success','final-head.png')]
bottom=[(f'Teacher frame {row["frame_index"]}: labeled input',f'frame-{row["frame_index"]:06d}-head-marked.png') for row in record['frames']]
assert len(bottom)==3
for j,row in enumerate([top,bottom]):
    y=88+j*420
    for i,(label,name) in enumerate(row):
        x=20+i*500
        draw.text((x,y),label,font=small,fill='black')
        with Image.open(root/name) as im:canvas.paste(im.convert('RGB').resize((480,360)),(x,y+32))
canvas.save(b/'public/recovery-example-1203.png')
print(json.dumps({'frames':record['episode']['frames'],'selected':[x['frame_index'] for x in record['frames']],
                  'native_success':record['receipt']['final_status']['eval_success']}))
