"""Readable actual frame/label/action examples from a completed joint dataset."""
import argparse,json,textwrap
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from PIL import Image,ImageDraw,ImageFont
from build_visual_pair import decode_image,HEAD

p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
a.output.mkdir(exist_ok=True,parents=True)
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
tasks={v['task_index']:v['task'] for v in map(json.loads,(a.dataset/'meta/tasks.jsonl').read_text().splitlines())}
receipts=list(map(json.loads,(a.dataset/'episodes_manifest.jsonl').read_text().splitlines()))
out=[]
for receipt in receipts:
 ep=receipt['episode_index'];table=pq.read_table(a.dataset/f'data/chunk-000/episode_{ep:06d}.parquet')
 rawpath=Path(receipt['canonical_parquet']);raw=pq.read_table(rawpath)
 labels=list(map(json.loads,(a.dataset/f'labels/episode_{ep:06d}.jsonl').read_text().splitlines()))
 segments=json.loads((a.dataset/f'annotations/episode_{ep:06d}.json').read_text())['segments']
 chosen=[s['start_frame'] for s in segments]
 canvas=Image.new('RGB',(960,len(chosen)*265+28),'white');draw=ImageDraw.Draw(canvas)
 draw.text((8,4),receipt['source']+' | original / marked / current instruction',font=font,fill='black')
 samples=[]
 for row,frame in enumerate(chosen):
  y=28+row*265
  for col,t in enumerate([raw,table]):
   rgb=decode_image(t[HEAD][frame].as_py(),rawpath.parents[2] if col==0 else a.dataset)
   canvas.paste(Image.fromarray(rgb).resize((320,240)),(col*320,y+22))
  draw.text((8,y),f'frame {frame}',font=font,fill='black')
  text=labels[frame]['instruction']
  draw.multiline_text((650,y+25),'\n'.join(textwrap.wrap(text,30)),font=font,fill='black',spacing=5)
  samples.append(dict(frame=frame,current_instruction=text,training_text=tasks[table['task_index'][frame].as_py()],
   state14=table['observation.state'][frame].as_py(),action14=table['action'][frame].as_py(),guidance=labels[frame]['guidance']))
 image=a.output/f'joint-{receipt["source"]}.png';canvas.save(image)
 out.append(dict(**receipt,image=image.name,samples=samples))
(a.output/'joint-samples.json').write_text(json.dumps(out,indent=2))
print(json.dumps(dict(output=str(a.output),episodes=len(out))))
