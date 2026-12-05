import json,sys,tarfile
from pathlib import Path
import numpy as np
from PIL import Image
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
sys.path[:0]=[str(B/'data'),str(B/'inference')]
from robotwin50_pipeline import episode_data
from build_visual_pair import prepare_source,decode_image,HEAD
c=next(c for c in json.loads((D/'source_manifest.json').read_text())['sources'] if c['name']=='shake_bottle_horizontally')
ep=int(sys.argv[1]) if len(sys.argv)>1 else 0
source=prepare_source(c);_,table,_,_,native,_=episode_data(c,source,ep)
namebase='shake-endpoint-raw-1205'+('' if ep==0 else f'-ep{ep}')
out=B/'results'/namebase;out.mkdir(exist_ok=True)
label=json.loads((D/'annotations'/c['name']/f'episode_{ep:06d}.json').read_text())
from shake_targets import add_shake_targets
from robotwin50_native import project_path
from build_visual_pair import calibration_at
report=add_shake_targets(label,native)
frames=sorted({f for r in report for f in r.get('canonical_frames',[])})
rows=[]
for f in frames:
 name=f'canonical-{f:04d}.png';raw=decode_image(table[HEAD][f].as_py(),source['root']);Image.fromarray(raw).save(out/name)
 arm=report[0]['arm'];at=int(native['indices'][f]);uv=project_path(native['arms'][arm]['tcp'][[at],:3],calibration_at(native['intrinsic'],at,(3,3)),calibration_at(native['extrinsic'],at,(3,4)),raw.shape,keep_outside=True)[0]
 rows.append(dict(canonical=f,native=at,file=name,arm=arm,tcp_uv=uv))
(out/'mapping.json').write_text(json.dumps(rows,indent=2))
with tarfile.open(B/'results'/f'{namebase}.tar.gz','w:gz') as tar:
 for p in out.iterdir():tar.add(p,arcname=p.name)
print(json.dumps(rows))
