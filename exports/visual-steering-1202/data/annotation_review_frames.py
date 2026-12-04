"""Render current labels on their real frames for semantic review, using the training code."""
import argparse,json,sys
from pathlib import Path
from PIL import Image,ImageDraw
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'inference'))
from robotwin50_pipeline import episode_data,frame_geometry
from build_visual_pair import prepare_source,decode_image,HEAD
from visual_guidance import render_guidance
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--label',type=Path,required=True)
p.add_argument('--output',type=Path,required=True);a=p.parse_args()
label=json.loads(a.label.read_text());manifest=json.loads((a.root/'source_manifest.json').read_text())
config=next(c for c in manifest['sources'] if c['name']==label['task']);source=prepare_source(config)
_,table,_,_,native,_=episode_data(config,source,label['episode_index']);tiles=[]
for i,s in enumerate(label['segments']):
 for frame in sorted({s['start_frame'],(s['start_frame']+s['end_frame'])//2,s['end_frame']}):
  raw=decode_image(table[HEAD][frame].as_py(),source['root']);marked=render_guidance(raw,frame_geometry(native,frame,s,raw,label['segments']))
  row=Image.new('RGB',(640,264),'white');draw=ImageDraw.Draw(row)
  draw.text((4,4),f'Segment {i} / canonical frame {frame} | raw head / current marked head',fill='black')
  row.paste(Image.fromarray(raw).resize((320,240)),(0,24));row.paste(Image.fromarray(marked).resize((320,240)),(320,24));tiles.append(row)
a.output.mkdir(parents=True,exist_ok=True);paths=[]
for n in range(0,len(tiles),4):
 page=Image.new('RGB',(640,264*len(tiles[n:n+4])),'white')
 for j,tile in enumerate(tiles[n:n+4]):page.paste(tile,(0,j*264))
 path=a.output/f'review-{n//4:02d}.jpg';page.save(path,quality=90);paths.append(str(path))
print(json.dumps(paths))
