"""Display recorded inputs/results as a reading figure; no synthetic frames."""
import hashlib, json, shutil, tarfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
b=Path(__file__).resolve().parents[1]
root=b/'private/reading-results-1203'
root.mkdir(exist_ok=True)
with tarfile.open(b/'private/reading-results-1203.tar') as archive:
    for item in archive:
        target=root/item.name
        assert item.isfile() and target.resolve().is_relative_to(root.resolve())
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(archive.extractfile(item).read())
for name in ['benchmark-1203.json','marker-follow-1203.json','marker-224-openpi.json']:
    shutil.copyfile(root/name,b/'public'/name)
shutil.copyfile(root/'formal-queue.json',b/'public/formal-queue-1203.json')
font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',24)
small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',20)
canvas=Image.new('RGB',(1320,1180),'white');draw=ImageDraw.Draw(canvas)
draw.text((25,14),'Same scene + same instruction; only release cross changes',font=font,fill='black')
draw.text((25,48),'Original Sidney policy, before visual/language SFT',font=small,fill='#444444')
arrays={}
for row,side in enumerate(['left','right']):
    run=root/f'marker-follow-{side}-1203'
    with np.load(run/'policy_inputs/call-000001.npz',allow_pickle=False) as z:
        arrays[side]={key:z[key].copy() for key in z.files}
    inp=Image.fromarray(arrays[side]['main_images'][0])
    final=Image.open(run/'final-head.png').convert('RGB')
    y=95+row*535
    draw.text((25,y),f'Request: {side.upper()} cross',font=font,fill='black')
    draw.text((680,y),'Actual final observation (147 actions)',font=small,fill='black')
    for col,image in enumerate([inp,final]):
        canvas.paste(image.resize((640,480)),(20+col*660,y+32))
canvas.save(b/'public/marker-follow-pair.png')
comparison=json.loads((b/'public/marker-follow-1203.json').read_text())
comparison['actual_first_inputs']={
    'state_exact_equal':bool(np.array_equal(arrays['left']['states'],arrays['right']['states'])),
    'wrists_exact_equal':bool(np.array_equal(arrays['left']['wrist_images'],arrays['right']['wrist_images'])),
    'marked_head_exact_equal':bool(np.array_equal(arrays['left']['main_images'],arrays['right']['main_images'])),
    'head_changed_pixels':int(np.any(arrays['left']['main_images']!=arrays['right']['main_images'],axis=-1).sum()),
}
(b/'public/marker-follow-1203.json').write_text(json.dumps(comparison,indent=2))
print(json.dumps(comparison['actual_first_inputs']))
