from pathlib import Path
import os, time, json, hashlib, re, collections, zipfile, io, sys, tempfile, shutil
from concurrent.futures import ThreadPoolExecutor
R=Path(__file__).resolve().parent
O=R/'vault198'
G=R.parents[1]
DATA=Path('/data')/Path.home().name
MODELS=DATA/'models/cabinet-clean-192'
REPO='yutenjiNyamu/SidneyXie-pi05_robotwin-backup'
DS='yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221'
EP='https://www.modelscope.cn'
TREES={'117-raw':G/'raw-selection','117-guided':G/'guided-selection','150expert':G/'one-selection150expert','152-trials':G/'style-selection152','159-style':G/'handoff170/style-selection159'}
os.umask(0o077)
def need(b,msg='verification failed'):
 if not b:raise ValueError(msg)
def read(f):return json.loads(f.read_bytes())
def put(p,x):
 with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as f:f.write(json.dumps(x,sort_keys=True).encode())
 Path(f.name).replace(p)
def ident(f):
 st=f.lstat()
 need(f.resolve()==f and f.is_file() and st.st_uid==os.getuid() and st.st_nlink==1)
 return [st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_blocks]
def sha(b):return hashlib.sha256(b).hexdigest()
def dig(f):
 h=hashlib.sha256()
 with f.open('rb') as fp:
  for b in iter(lambda:fp.read(4<<20),b''):h.update(b)
 return h.hexdigest()
def tree(api,repo=DS):
 out={}
 for page in range(1,100):
  rows=api.get_dataset_files(repo,page_size=100,page_number=page)
  for r in rows:
   if r['Type'] not in ('tree','dir'):out[r['Path']]=[r.get('Sha256'),r['Size']]
  if len(rows)<100:return out
 raise ValueError('unbounded catalog')
def model(api):
 return {r['Path']:[r['Sha256'],r['Size']] for r in api.get_model_files(REPO,recursive=True) if r['Type'] not in ('tree','dir')}
def index():
 from modelscope.hub.api import HubApi,ModelScopeConfig
 api=HubApi(endpoint=EP)
 need(ModelScopeConfig.get_user_info()[0]=='yutenjiNyamu' and api.get_cookies(cookies_required=True))
 for name,func in [('model',model),('datasets',tree)]:
  files=func(api);put(O/(name+'.json'),files)
  print(name,len(files),flush=True)
def snapshots(item):
 k,d=item
 res={}
 attrs=collections.Counter()
 for base,dirs,files in os.walk(d):
  for name in files:
   if not name.endswith('.npz'):continue
   f=Path(base)/name
   st=ident(f)
   b=f.read_bytes()
   with zipfile.ZipFile(io.BytesIO(b)) as z:
    for ent in z.infolist():
     with z.open(ent) as ff:header=ff.read(130)
     need(ent.filename.endswith('.npy') and header[:6]==b'\x93NUMPY' and not re.search(rb"['\"]descr['\"]:\s*['\"][|<>]?O",header))
     attrs[ent.filename]+=1
   need(ident(f)==st)
   res[f.relative_to(d).as_posix()]=[st,sha(b),zipfile.crc32(b)]
 put(O/(k+'.json'),res)
 print(k,len(res),sum(v[0][4] for v in res.values())*512,len(attrs),flush=True)
 return len(res)
def weights():
 rows=read(R/'weight-check197.json')['rows']
 files={}
 for run,step,h,n,_ in rows:
  need(run in ('gar143-one','gar149a-one','gar152-one') and step in (30000,45000))
  f=MODELS/run/'checkpoints'/f'global_step_{step}/actor/model_state_dict/full_weights.pt'
  i=ident(f);need(i[2]==n and dig(f)==h and ident(f)==i)
  files[run+'/'+str(step)]=[i,h]
 need(len(files)==6)
 put(O/'weights.json',files)
 print('weights',len(files),flush=True)
if __name__=='__main__':
 O.mkdir(exist_ok=True,mode=0o700)
 need(O.resolve()==O and O.stat().st_uid==os.getuid())
 with ThreadPoolExecutor(5)as pool:
  cloud=pool.submit(index)
  params=pool.submit(weights)
  cnt=list(pool.map(snapshots,TREES.items()))
  print('file counts',cnt,flush=True)
  need(sum(cnt)==77672)
  params.result();cloud.result()
 print('done',flush=True)
