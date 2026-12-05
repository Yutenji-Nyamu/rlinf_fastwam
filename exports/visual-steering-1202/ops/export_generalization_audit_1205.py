"""A fresh held-out sample from every task, plus reported cases; CPU only."""
import json,random,sys,tarfile,time
from pathlib import Path
from PIL import Image,ImageDraw
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
sys.path[:0]=[str(B/'data'),str(B/'inference')]
from robotwin50_pipeline import episode_data,frame_geometry
from build_visual_pair import prepare_source,decode_image,HEAD
from visual_guidance import render_guidance
from review_frames import semantic_review_frames
out=B/'results/generalization-audit-1205';out.mkdir(exist_ok=True)
old=json.loads((B/'results/multi-episode-review-1204/gallery.json').read_text())
shown={t['task']:{e['episode'] for e in t['episodes']} for t in old['tasks']}
focus={'handover_mic','scan_object','stack_blocks_two','stack_blocks_three'}
manifest=json.loads((D/'source_manifest.json').read_text());records=[]
for c in sorted(manifest['sources'],key=lambda c:c['name']):
 task=c['name'];rng=random.Random('fresh-1205-evening:'+task)
 unseen=rng.sample(sorted(set(range(50))-shown[task]),2 if task in focus else 1)
 chosen=sorted(set(unseen)|(shown[task] if task in focus else set()))
 source=prepare_source(c)
 for ep in chosen:
  label=json.loads((D/'annotations'/task/f'episode_{ep:06d}.json').read_text())
  _,table,state,action,native,prompts=episode_data(c,source,ep)
  segments=label['segments'];frames=semantic_review_frames(segments,len(prompts),native['indices'])
  sheet=Image.new('RGB',(1280,264*((len(frames)+3)//4)),(235,238,241));draw=ImageDraw.Draw(sheet);samples=[]
  for i,f in enumerate(frames):
   s=next(s for s in segments if s['start_frame']<=f<=s['end_frame'])
   raw=decode_image(table[HEAD][f].as_py(),source['root']);g=frame_geometry(native,f,s,raw,segments)
   img=render_guidance(raw,g);x=(i%4)*320;y=(i//4)*264
   draw.text((x+3,y+2),f'{task} ep{ep} f{f}',fill='black');sheet.paste(Image.fromarray(img).resize((320,240)),(x,y+24))
   samples.append(dict(frame=f,phase=s['semantic_phase'],instruction=s['instruction'],guidance=g))
  sheet.save(out/f'{task}-{ep:02d}.jpg',quality=91)
  record=dict(task=task,episode=ep,fresh=ep in unseen,frames=len(prompts),samples=samples,segments=segments,
    v4=label.get('visual_review_version'),pending=label.get('target_review_pending'))
  if task in focus:(out/f'{task}-{ep:02d}.json').write_text(json.dumps(record,indent=2))
  records.append(record)
  if task=='handover_mic' and ep in (0,*unseen):
   for s in segments:
    if not any(w in s['semantic_phase'] for w in ['receiv','handover_release']):continue
    for f in [s['start_frame'],(s['start_frame']+s['end_frame'])//2]:
     for cam in ['cam_high','cam_left_wrist','cam_right_wrist']:
      rgb=decode_image(table['observation.images.'+cam][f].as_py(),source['root'])
      Image.fromarray(rgb).save(out/f'mic-{ep}-{f}-{cam}.jpg',quality=94)
  print(json.dumps(dict(task=task,episode=ep,fresh=ep in unseen)),flush=True)
report=dict(time=time.time(),seed='fresh-1205-evening',selection='Uniform random excluding all previous gallery examples; two unseen per focus task, one per other task; additionally re-read reported examples.',records=records)
(out/'audit.json').write_text(json.dumps(report,indent=2))
with tarfile.open(B/'results/generalization-audit-1205.tar.gz','w:gz') as tar:
 for p in out.iterdir():tar.add(p,arcname=p.name)
print(json.dumps(dict(complete=True,episodes=len(records),fresh=sum(r['fresh'] for r in records))))
