import io,json,sys,zipfile
from pathlib import Path
import h5py,numpy as np
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
sys.path[:0]=[str(B/'data'),str(B/'inference')]
from robotwin50_pipeline import episode_data,calibration_at
from build_visual_pair import prepare_source,decode_image,HEAD
from PIL import Image
cfg=next(c for c in json.loads((D/'source_manifest.json').read_text())['sources'] if c['name']=='place_empty_cup')
src=prepare_source(cfg);_,table,state,action,native,prompts=episode_data(cfg,src,4)
key=cfg['native_keys'];member=cfg['native_file_template'].format(episode_index=4)
with zipfile.ZipFile(cfg['native_archive']) as z:h=h5py.File(io.BytesIO(z.read(member)),'r')
intr=calibration_at(native['intrinsic'],0,(3,3));ext=calibration_at(native['extrinsic'],0,(3,4))
out={'keys':key,'event_position':cfg['event_position'],'intrinsic':intr.tolist(),'rows':[]}
for f in [0,74,150]:
 raw=np.asarray(h[key['right_endpose']][f]);xyz=np.append(raw[:3],1)@ext.T;pix=xyz@intr.T
 out['rows'].append(dict(frame=f,eef=raw.tolist(),eef_uv=(pix[:2]/pix[2]).tolist(),tcp=native['arms']['right']['tcp'][f].tolist()))
out['native_image_size']=Image.open(io.BytesIO(np.asarray(h[key['head_rgb']][0]).tobytes())).size
native_rgb=Image.open(io.BytesIO(np.asarray(h[key['head_rgb']][0]).tobytes())).convert('RGB')
canonical=Image.fromarray(decode_image(table[HEAD][0].as_py(),src['root']))
canonical.save(B/'results/cup-canonical-first.jpg',quality=94)
sheet=Image.new('RGB',(1280,480),'white');sheet.paste(native_rgb.resize((640,480)),(0,0));sheet.paste(canonical,(640,0));sheet.save(B/'results/cup-native-vs-canonical.jpg',quality=92)
out['image_mae_resize']=float(np.abs(np.asarray(native_rgb.resize(canonical.size)).astype(float)-np.asarray(canonical).astype(float)).mean())
out['canonical_size']=canonical.size
out['image_mae_channel_reverse']=float(np.abs(np.asarray(native_rgb.resize(canonical.size))[:,:,::-1].astype(float)-np.asarray(canonical).astype(float)).mean())
out['raw_image_pixel_projection_scale']=[native['intrinsic'].shape,list(h[key['intrinsic_cv']].shape)]
out['extrinsic']=ext.tolist()
out['native_camera_intrinsic']=np.asarray(h[key['intrinsic_cv']][0]).tolist()
out['source']=(B/'robotwin-source-cache/envs/place_empty_cup.py').read_text()
print(json.dumps(out,ensure_ascii=False))
