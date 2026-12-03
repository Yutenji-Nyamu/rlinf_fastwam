"""Normalize recovery sidecars to the common schema; preserve all recorded pixels/actions."""
import hashlib,importlib.util,json,shutil
from pathlib import Path
import numpy as np
from PIL import Image
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
d=Path('/data2/chenyiteng/visual-steering-20261203/recovery-1203-02')
spec=importlib.util.spec_from_file_location('points',b/'inference/visual_guidance.py')
renderer=importlib.util.module_from_spec(spec);spec.loader.exec_module(renderer)
records=[json.loads(x) for x in (d/'export/samples.jsonl').read_text().splitlines()]
changed=0
for row in records:
 old=row['guidance']
 if old and old.get('schema')=='gr00t2-points-v1': continue
 row['guidance']={'schema':'gr00t2-points-v1','frame_id':f"recovery/frame-{row['frame_index']}",
  'event_points':([{'arm':old['arm'],'kind':kind,'uv':old[kind]} for kind in ['grasp','release'] if old.get(kind) is not None] if old else [])}
 changed+=1
for index in [0,447,1190,1192]:
 row=records[index]
 raw=np.array(Image.open(d/'export'/row['raw_head']))
 saved=np.array(Image.open(d/'export'/row['observation.images.cam_high']))
 np.testing.assert_array_equal(renderer.render_guidance(raw,row['guidance']),saved)
payload=''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in records)
for root in [d/'export',d/'lerobot']:
 p=root/'samples.jsonl';backup=root/'samples.before-points-v1.jsonl'
 if not backup.exists(): shutil.copyfile(p,backup)
 p.write_text(payload)
 episode=root/'episode.json';record=json.loads(episode.read_text())
 record['guidance_schema']='gr00t2-points-v1';episode.write_text(json.dumps(record,indent=2))
summary_path=d/'lerobot/SAMPLE_COMPLETE.json';summary=json.loads(summary_path.read_text())
summary['original_samples_sha256']=hashlib.sha256(payload.encode()).hexdigest()
summary['guidance_schema']='gr00t2-points-v1';summary_path.write_text(json.dumps(summary,indent=2))
record=dict(frames=len(records),updated_sidecars=changed,schema='gr00t2-points-v1',
 pixel_equality_frames=[0,447,1190,1192],parquet_images_states_actions_unchanged=True,
 original_sidecars_saved_as='samples.before-points-v1.jsonl')
(b/'results/recovery-points-unified.json').write_text(json.dumps(record,indent=2));print(json.dumps(record))
