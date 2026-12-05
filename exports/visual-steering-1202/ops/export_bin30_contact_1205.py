"""Read the uncertain real contact from head/wrist frames and recorded commands."""
import json,sys,tarfile
from pathlib import Path
from PIL import Image
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
sys.path[:0]=[str(B/'data'),str(B/'inference')]
from robotwin50_pipeline import episode_data
from build_visual_pair import prepare_source,decode_image
c=next(c for c in json.loads((D/'source_manifest.json').read_text())['sources'] if c['name']=='put_bottles_dustbin')
source=prepare_source(c);_,table,state,action,native,prompts=episode_data(c,source,30)
out=B/'results/bin30-contact';out.mkdir(exist_ok=True)
rows=[]
for f in [127,138,161,180,196]:
 for cam in ['cam_high','cam_left_wrist','cam_right_wrist']:
  key='observation.images.'+cam
  if key not in table.column_names:continue
  name=f'{f:04d}-{cam}.png'
  Image.fromarray(decode_image(table[key][f].as_py(),source['root'])).save(out/name)
 rows.append(dict(frame=f,state=state[f].tolist(),action=action[f].tolist()))
(out/'evidence.json').write_text(json.dumps(dict(frames=rows,label=json.loads((D/'annotations/put_bottles_dustbin/episode_000030.json').read_text())),indent=2))
with tarfile.open(B/'results/bin30-contact.tar.gz','w:gz') as tar:
 for p in out.iterdir():tar.add(p,arcname=p.name)
print(json.dumps(dict(images=len(list(out.glob('*.png'))),frames=rows)))
