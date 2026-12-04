"""Inspect two remaining marker complaints with actual renderer inputs and images."""
import json,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
sys.path[:0]=[str(B/'data'),str(B/'inference')]
from robotwin50_pipeline import episode_data,frame_geometry,calibration_at
from robotwin50_language import validate_labels
from build_visual_pair import prepare_source,decode_image,HEAD
from visual_guidance import render_guidance
sources=json.loads((D/'source_manifest.json').read_text())['sources'];result=[]
for task,ep in [('place_empty_cup',4),('put_bottles_dustbin',30),('dump_bin_bigbin',44)]:
 a=json.loads((D/'annotations'/task/f'episode_{ep:06d}.json').read_text())
 cfg=next(c for c in sources if c['name']==task);src=prepare_source(cfg)
 _,table,state,actions,native,prompts=episode_data(cfg,src,ep)
 seg=validate_labels(a,task,ep,len(prompts));frames=sorted({0,len(prompts)-1,*[(s['start_frame']+s['end_frame'])//2 for s in seg],*[s['start_frame'] for s in seg]})
 row={'task':task,'episode':ep,'segments':seg,'samples':[], 'event_projection':[],'alignment':cfg['frame_alignment']};tiles=[]
 intr=calibration_at(native['intrinsic'],int(native['indices'][0]),(3,3));extr=calibration_at(native['extrinsic'],int(native['indices'][0]),(3,4))
 for arm,kind,at in sorted({(e['arm'],e['kind'],e['native_frame']) for s in seg for e in s['verified_events']}):
  tcp=native['arms'][arm]['tcp'][at,:3];xyz=np.append(tcp,1)@extr.T;pixel=xyz@intr.T
  row['event_projection'].append(dict(arm=arm,kind=kind,frame=at,tcp=tcp.tolist(),uv=(pixel[:2]/pixel[2]).tolist(),depth=float(xyz[2])))
 for f in frames:
  s=next(s for s in seg if s['start_frame']<=f<=s['end_frame']);rgb=decode_image(table[HEAD][f].as_py(),src['root'])
  g=frame_geometry(native,f,s,rgb,seg);marked=render_guidance(rgb,g)
  row['samples'].append({'frame':f,'phase':s['semantic_phase'],'guidance':g})
  im=Image.new('RGB',(320,264),'white');im.paste(Image.fromarray(marked).resize((320,240)),(0,24));ImageDraw.Draw(im).text((5,3),str(f)+' '+s['semantic_phase'],fill='black');tiles.append(im)
 sheet=Image.new('RGB',(320*4,264*((len(tiles)+3)//4)),'white')
 for i,im in enumerate(tiles):sheet.paste(im,((i%4)*320,(i//4)*264))
 sheet.save(B/'results'/f'corner-{task}-{ep:02d}.jpg',quality=90);result.append(row)
(B/'results/last-contact-examples-1204.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(result,ensure_ascii=False))
