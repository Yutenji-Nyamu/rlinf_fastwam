import json,sys
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
sys.path.insert(0,str(B/'data'))
from robotwin50_pipeline import episode_data,frame_geometry
from build_visual_pair import prepare_source,decode_image,HEAD
from shake_targets import add_shake_targets
manifest=json.loads((D/'source_manifest.json').read_text());rows=[]
for task in ['shake_bottle','shake_bottle_horizontally']:
 c=next(c for c in manifest['sources'] if c['name']==task);src=prepare_source(c)
 for ep in range(50):
  _,table,_,_,native,_=episode_data(c,src,ep);a=json.loads((D/'annotations'/task/f'episode_{ep:06d}.json').read_text())
  report=add_shake_targets(a,native)
  # Projection only needs the image shape; do not decode every RGB again.
  raw=decode_image(table[HEAD][0].as_py(),src['root'])
  for s in a['segments']:
   for f in range(s['start_frame'],s['end_frame']+1):
    g=frame_geometry(native,f,s,raw,a['segments'])
    keys=[(p['arm'],p['kind']) for p in g['event_points']];assert len(keys)==len(set(keys))
  rows.append(dict(task=task,episode=ep,report=report))
  (B/'results/shake-targets-all100-1205.json').write_text(json.dumps(rows,indent=2))
print(json.dumps(dict(episodes=len(rows),needs_review=[r for r in rows if any(x['status']=='needs_endpoint_review' for x in r['report'])])))
