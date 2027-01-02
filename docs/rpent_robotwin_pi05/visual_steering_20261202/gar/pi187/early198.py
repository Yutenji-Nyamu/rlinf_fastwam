"""Rebuild the original 117 guided archives in memory using the legacy metadata encoder."""
from vault198 import *
from modelscope.hub.api import HubApi
sys.path.insert(0,str(G.parents[2]/'ops'))
os.environ['PAIRED_STAGE']=str(O)
from paired_runs_archive import encode
ARCH=G/'archive143'
FIRST='yutenjiNyamu/RoboTwin-pi05-Evaluations-261214'
PREFIX='gar-v1/put_object_cabinet-261221'
root=TREES['117-guided']
def payload(f):
 raw=f.read_bytes()
 if f.suffix=='.json':return encode(json.loads(raw))
 if f.suffix=='.jsonl':return b''.join(encode(json.loads(x)) for x in raw.splitlines())
 return raw
def check(obj):
 key=PREFIX+'/'+obj['file']
 label=obj['label']
 d=root/'rollouts'/label/'formal/A'
 output={}
 with tempfile.TemporaryFile(dir=Path.home())as fp:
  with zipfile.ZipFile(fp,'w')as out:
   def add(f):
    n=f.name if f.parent==root else 'formal/A/'+f.relative_to(d).as_posix()
    x=zipfile.ZipInfo(n,(2026,12,21,0,0,0))
    x.compress_type=zipfile.ZIP_DEFLATED if n.endswith(('.json','.jsonl')) else zipfile.ZIP_STORED
    data=payload(f);out.writestr(x,data)
    if f.suffix=='.npz':
     h=sha(data)
     need(local[f.relative_to(root).as_posix()][1]==h)
     output[h]=[key,n]
   add(root/(label+'.json'))
   for f in sorted(d.glob('batches-g*.jsonl')):add(f)
   add(d/'summary.json')
   for seed in sorted(d.glob('seed-*'),key=lambda item:int(item.name[5:])):
    for f in sorted(seed.iterdir()):add(f)
  measure=fp.tell()
  fp.seek(0);h=hashlib.sha256()
  for chunk in iter(lambda:fp.read(4<<20),b''):h.update(chunk)
  need([h.hexdigest(),measure]==[obj['sha256'],obj['size']]==catalog[key],key)
 print('verified',key,len(output),flush=True)
 return output
if __name__=='__main__':
 api=HubApi(endpoint=EP)
 catalog={v['Path']:[v['Sha256'],v['Size']] for v in api.get_dataset_files(FIRST,root_path=PREFIX,page_size=100) if v['Type'] not in ('tree','dir')}
 local=read(O/'117-guided.json')
 items=read(ARCH/'stage'/PREFIX/'index.json')['groups']
 need(len(items)==15 and len(local)==21540)
 put(O/'first-catalog.json',catalog)
 with ThreadPoolExecutor(3)as pool:
  result={h:r for row in pool.map(check,items)for h,r in row.items()}
 need(len(result)==20388)
 put(O/'guided.json',result)
 print('confirmed',len(result))
