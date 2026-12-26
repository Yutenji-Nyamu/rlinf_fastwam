"""Keep a local immutable-checkpoint directory entry independent of later retention pruning."""
from pathlib import Path
import json,os,hashlib
m=Path(__file__).resolve().parent
root=Path('/data')/Path.home().name/'models'
base=root/'protected-eval'
assert base.is_dir() and not base.is_symlink() and base.resolve()==base and base.stat().st_uid==os.getuid()
checkpoint=root/'cabinet-clean-192/gar174-one/checkpoints/global_step_90000'
w='actor/model_state_dict/full_weights.pt'
src=checkpoint/w
meta=json.loads((m/'model-pre180.json').read_bytes())
assert meta['path']=='experts/put_object_cabinet/gar174-h100-90000'
assert src.resolve()==src and src.stat().st_size==2773889747
assert json.loads((checkpoint/'size_policy.json').read_bytes())['step']==90000
out=base/'gar174-h100-20261226/global_step_90000'
assert out.resolve()==out
(out/w).parent.mkdir(parents=True,exist_ok=True)
assert out.resolve()==out
def sha(f):
 h=hashlib.sha256()
 with f.open('rb')as a:
  for b in iter(lambda:a.read(8<<20),b''):h.update(b)
 return h.hexdigest()
for key in [w,'size_policy.json']:
 f=out/key
 assert f.resolve()==f and (checkpoint/key).resolve()==checkpoint/key
 if not f.exists():os.link(checkpoint/key,f)
 assert f.samefile(checkpoint/key)
assert sha(out/w)==meta['weight']
entry=dict(id='gar174-h100-90000',host='sz1',task='put_object_cabinet',source_step=90000,role='GAR H100 style milestone 749/768, fast CFG 1, reactive one-step',kind='gar-ae-125',evaluation=dict(successes=189,episodes=192,median_steps=222),protected=str(out/w),source=str(src),bytes=src.stat().st_size,tensor_count=210,sha256=meta['weight'],modelscope=meta['repo']+'/'+meta['path'],do_not_delete=True)
(m/'protected180.json').write_text(json.dumps(entry,indent=2)+'\n')
print('protected',src.stat().st_nlink,entry['sha256'])
