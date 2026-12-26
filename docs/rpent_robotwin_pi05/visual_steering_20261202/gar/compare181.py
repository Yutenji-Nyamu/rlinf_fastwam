"""Run from multi181 with numpy to compare the fixed-width solo and parallel run and audit captured prefixes."""
import json, numpy as np,sys
from pathlib import Path
D=Path.cwd();F=D.parent/'round181order'
u=D/'probe/seed-0';v=D/'tasks/put_object_cabinet/episodes/seed-0'
read=lambda x: json.loads(x.read_bytes())
a=read(u/'result.json');b=read(v/'result.json')
doc=dict(task=a['task'],seed=a['seed'],limit=a['limit'],steps=a['steps'],success=a['success'],same_noise=[t['noise'] for t in a['calls']]==[t['noise']for t in b['calls']],same_bank=a['sha256']==b['sha256'],arrays={})
for fn in ('rollout.npz','rgb.npz'):
 with np.load(u/fn)as m,np.load(v/fn)as n:
  for col in m.files:
   x=m[col];y=n[col]
   assert np.array_equal(x,y)
   doc['arrays'][col]=dict(shape=x.shape,same=True)
assert doc['same_noise'] and doc['same_bank']
doc['screened_handover']=sum(read(f)['status']=='passed' for f in (D/'tasks/handover_block/screen').glob('*.json'))
cases=read(F/'plan181.json')['order'];assert len(cases)==78
passed=[];first={}
for row in cases:
 key=row['key'];folder=F/'frames'/key;tag=folder/'pass.json'
 if not tag.exists():continue
 r=read(tag)
 assert r['stable'] and r['success'] and r['world_error']<1e-5
 assert all(r[k]==row[k] for k in ['events','n','seed','key'])
 z=np.load(folder/'rgb.npy',mmap_mode='r')
 assert z.shape==(row['n'],3,240,320,3)
 assert np.array_equal(first.setdefault(r['seed'],z[0].copy()),z[0])
 passed.append(key)
doc['captured']=passed
print(json.dumps(doc))
