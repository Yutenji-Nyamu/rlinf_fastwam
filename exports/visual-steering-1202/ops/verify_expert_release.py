from pathlib import Path
import argparse,hashlib,io,json,sys,tempfile,zipfile
import numpy as np
from PIL import Image
def sha(path):
 with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--source-manifest',type=Path,required=True);a=p.parse_args()
 folder=a.folder; version=json.loads((folder/'manifest.json').read_bytes())['version']
 bundle=folder/f'robotwin50-expert-visual-v{version}.zip'
 sources={c['name']:c for c in json.loads(a.source_manifest.read_bytes())['sources']}
 with tempfile.TemporaryDirectory(dir=folder) as tmp:
  root=Path(tmp)
  with zipfile.ZipFile(bundle) as z:
   assert z.testzip() is None
   z.extractall(root)
  sys.path.insert(0,str(root))
  from read_expert_release import read_frame
  manifest=json.loads((root/'manifest.json').read_bytes())
  checked=frames=total=0;pending=[];row_total=0
  for task in manifest['tasks']:
   with zipfile.ZipFile(root/'tasks'/(task['task']+'.zip')) as archive:
    assert archive.testzip() is None
    for e in task['episodes']:
     pre=f"episode_{e['episode']:06d}/";total+=1;frames+=e['frames']
     label=json.loads(archive.read(pre+'label.json'))
     assert label['task']==task['task'] and label['episode_index']==e['episode']
     with np.load(io.BytesIO(archive.read(pre+'qpos.npz')),allow_pickle=False) as q:
      assert q['state'].shape==q['action'].shape==(e['frames'],14) and len(q['native_frame'])==e['frames']
     if e['reviewed']:
      row=json.loads(archive.read(pre+'frames.json'))
      assert len(row['rows'])==e['frames'] and all(0<=s<len(label['segments']) and 0<=t<len(row['prompts']) and 0<=g<len(row['guidance']) for s,t,g in row['rows'])
      checked+=1;row_total+=e['frames']
     else:
      assert pre+'frames.json' not in archive.namelist()
      pending.append([task['task'],e['episode']])
  assert (total,checked,frames,row_total)==(manifest['episodes'],manifest['reviewed'],manifest['frames'],manifest['reviewed_frames'])
  name='place_bread_skillet'; ep=0; f=135;cfg=sources[name]
  sample=folder/'example-place_bread_skillet-000000.parquet'
  canonical=read_frame(root,name,ep,f,parquet=sample)
  native=read_frame(root,name,ep,f,native_zip=Path(cfg['native_archive']))
  assert np.array_equal(canonical['marked'],np.asarray(Image.open(folder/'example-marked.png')))
  checks={c:dict(exact=bool(np.array_equal(canonical[c],native[c])),mean_abs_rgb=float(np.abs(canonical[c].astype(float)-native[c]).mean())) for c in ['head','left_wrist','right_wrist','marked']}
  assert all(c['exact'] for c in checks.values())
  task_camera_checks=[]
  for i,task in enumerate(manifest['tasks']):
   name_i=task['task']; cfg_i=sources[name_i]; candidates=[e for e in task['episodes'] if e['reviewed']];e=candidates[(i*7+5)%len(candidates)]
   frame_i=(19*i+11)%e['frames'];ep_i=e['episode'];root_i=Path(cfg_i['canonical_root']);info=json.loads((root_i/'meta/info.json').read_bytes())
   path_i=root_i/info['data_path'].format(episode_chunk=ep_i//info['chunks_size'],episode_index=ep_i)
   a_i=read_frame(root,name_i,ep_i,frame_i,parquet=path_i)
   b_i=read_frame(root,name_i,ep_i,frame_i,native_zip=Path(cfg_i['native_archive']))
   equal=all(np.array_equal(a_i[k],b_i[k]) for k in ('head','left_wrist','right_wrist','marked'))
   if not equal: raise ValueError(f'Camera conversion differs for {name_i}/{ep_i}/{frame_i}')
   task_camera_checks.append([name_i,ep_i,frame_i])
  import pyarrow.parquet as pq
  t=pq.read_table(sample,columns=['observation.images.cam_high','observation.images.cam_left_wrist','observation.images.cam_right_wrist'])
  for col in t.column_names:
   assert all(x.get('bytes') and not any(s in str(x.get('path') or '') for s in ('/home/','/data/','/data2/','C:\\\\Users')) for x in t[col].to_pylist())
  report=dict(tasks=len(manifest['tasks']),episodes=total,reviewed=checked,frames=frames,reviewed_frames=row_total,pending=pending,standalone_example=dict(task=name,episode=ep,frame=f,training_render_pixel_exact=True,native_vs_canonical=checks),camera_checks=task_camera_checks,bundle_sha256=sha(bundle))
  if version=='0.1.1':
   from verify_expert_anchor_frames import verify_frames
   report['calibrated_target_checks']=verify_frames(root,folder,a.source_manifest,sources)
  (folder/'verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
if __name__=='__main__':main()
