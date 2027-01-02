"""Check the restore map offline. Use one real member per archive already on local disk."""
from restore198 import plan,restore
from data198 import STAGE,BASE
from vault198 import *
from early198 import FIRST
from dedup198 import loc
import tempfile
def check():
 rec=read(O/'data-plan.json')
 with zipfile.ZipFile(STAGE/'restore.zip')as zi:
  data=json.loads(zi.read('restore.json'))
 jobs=plan(data,TREES)
 need(sum(map(len,jobs.values()))==77672)
 need(set(data['files'])==set(TREES))
 root=Path.home()
 seen=collections.Counter()
 with tempfile.TemporaryDirectory(dir=root)as tmp:
  for (repo,key),entries in jobs.items():
   if key.startswith(BASE):
    f=STAGE/Path(key).name
    with zipfile.ZipFile(f)as zz:
     for row in entries:restore(zz,row,Path(tmp))
    seen['supplement']+=len(entries)
   elif key in loc:
    with zipfile.ZipFile(loc[key])as zz:restore(zz,entries[0],Path(tmp))
    seen['legacy']+=1
   elif repo==FIRST or key.startswith(('evaluation/gar152-style/','evaluation/gar163-dec24/')):
    # Other indexes were verified by reconstruction or by downloading the published archive.
    seen['checked_separately']+=1
   else:raise ValueError(key)
  counts=collections.Counter()
  for x in Path(tmp).rglob('*.npz'):
   parts=x.relative_to(tmp).parts
   f=TREES[parts[0]].joinpath(*parts[1:])
   need(dig(x)==dig(f));counts[parts[0]]+=1
  need(sum(counts.values())==seen['legacy']+seen['supplement'])
 print('restored',dict(counts),'archives',len(jobs),'checks',dict(seen))
if __name__=='__main__':check()
