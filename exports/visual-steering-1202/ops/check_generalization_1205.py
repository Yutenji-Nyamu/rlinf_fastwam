import json,sys
from pathlib import Path
import numpy as np
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
sys.path[:0]=[str(B/'data'),str(B/'inference')]
from robotwin50_pipeline import episode_data,frame_geometry
from build_visual_pair import prepare_source,decode_image,HEAD
from refine_receiver_stage import refine_handover_stage
from review_frames import semantic_review_frames
for p in ['data/review_destination_points.py','data/refine_receiver_stage.py','data/review_frames.py']:
 compile((B/p).read_text(),str(B/p),'exec')
rows=[];stack=[]
for c in json.loads((D/'source_manifest.json').read_text())['sources']:
 if c['name'] not in ('handover_mic','handover_block','put_bottles_dustbin','stack_blocks_two','stack_blocks_three'):continue
 source=prepare_source(c)
 for ep in range(50):
  label=json.loads((D/'annotations'/c['name']/f'episode_{ep:06d}.json').read_text())
  _,table,_,action,native,prompts=episode_data(c,source,ep)
  if c['name'].startswith('stack_'):
   for s in label['segments']:
    f=s['start_frame'];rgb=decode_image(table[HEAD][f].as_py(),source['root'])
    g=frame_geometry(native,f,s,rgb,label['segments'])
    eligible=any(e['kind']=='grasp' and native['indices'][f]<=e['native_frame']<=native['indices'][s['end_frame']] for e in s['verified_events'])
    stack.append(dict(task=c['name'],episode=ep,frame=f,expected_acquisition=eligible,source_present=any(p['kind']=='source' for p in g['event_points'])))
   continue
  new,r=refine_handover_stage(label,action,native['indices'])
  assert new['segments'][0]['start_frame']==0 and new['segments'][-1]['end_frame']==len(prompts)-1
  assert all(b['start_frame']==a['end_frame']+1 for a,b in zip(new['segments'],new['segments'][1:]))
  again,r2=refine_handover_stage(new,action,native['indices']);assert r2['status']!='split'
  rows.append(dict(task=c['name'],episode=ep,**r))
out=dict(handover=rows,stack=stack,stack_missing=[r for r in stack if r['expected_acquisition'] and not r['source_present']])
(B/'results/generalization-structural-check-1205.json').write_text(json.dumps(out,indent=2))
from collections import Counter
print(json.dumps(dict(handover_counts=dict(Counter(r['task']+':'+r['status'] for r in rows)),stack_cycles=len(stack),stack_missing=out['stack_missing'])))
