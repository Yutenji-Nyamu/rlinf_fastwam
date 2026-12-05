import json,zipfile,io
from pathlib import Path
import h5py
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
for task in ['beat_block_hammer','dump_bin_bigbin','handover_mic','handover_block','place_bread_skillet','put_object_cabinet','shake_bottle','shake_bottle_horizontally']:
 p=D/'target-review-1205'/task/'episode_000000.json'
 if not p.exists():continue
 r=json.loads(p.read_text())
 print(json.dumps(dict(task=task,status=r['status'],version=r.get('version'),segments=r.get('response',{}).get('segments'),notes=r.get('response',{}).get('notes')),ensure_ascii=False))
c=next(c for c in json.loads((D/'source_manifest.json').read_text())['sources'] if c['name']=='dump_bin_bigbin')
with zipfile.ZipFile(c['native_archive']) as z:
 prefix=c['native_file_template'].split('/data/')[0]
 info=json.loads(z.read(prefix+'/scene_info.json'));print('SCENE',str(info)[:2200])
 with h5py.File(io.BytesIO(z.read(c['native_file_template'].format(episode_index=0))),'r') as h:
  print('H5_ROOTS',list(h));print('H5_OTHER',{k:list(h[k]) if isinstance(h[k],h5py.Group) else str(h[k].shape) for k in h})
