"""Append only missing numeric GAR objects, preserving every original relative path."""
from vault198 import *
from weights198 import REF,retry
from modelscope.hub.api import HubApi,ModelScopeConfig
import requests,fcntl
BASE='evaluation/gar-history-198'
URL=EP+'/datasets/'+DS+'/resolve/master/'
STAGE=Path.home()/'gar-history-187'/'supplement198'
CONFIG={'117-raw':'166_assets170.md','117-guided':'64_matrix.md','150expert':'108_steer150.md',
        '152-trials':'130_eval155.md','159-style':'177_results173.md'}
ALLOWED={'head','model_head','wrists','state','actions','step_xyz_tcp_grip_qpos','step','issued14',
 'guide14','known14','object_xyz','drawer_xyz','handle_xyz','left_tcp_xyz','right_tcp_xyz','grip','qpos_target14'}
def local_bytes(f,h,i):
 need(ident(f)==i)
 b=f.read_bytes()
 need(sha(b)==h and ident(f)==i)
 with zipfile.ZipFile(io.BytesIO(b)) as zz:
  for e in zz.infolist():
   need(e.filename in {x+'.npy' for x in ALLOWED})
   with zz.open(e)as z:head=z.read(128)
   need(re.search(rb"['\"]descr['\"]:\s*['\"][|<>]?[fiub]\d+",head),e.filename)
 return b
def make():
 old=read(O/'existing.json');catalog=read(O/'source-catalog.json')
 STAGE.mkdir(mode=0o700,exist_ok=True)
 need(STAGE.resolve()==STAGE and STAGE.stat().st_uid==os.getuid() and shutil.disk_usage(STAGE).free>8<<30)
 manifest={};objects={};pending={};stat={};source={}
 for k,root in TREES.items():
  selected=read(O/(k+'.json'))
  refs=manifest[k]={}
  for name,(i,h,crc) in selected.items():
   need(re.fullmatch(r'[a-zA-Z0-9_./-]+\.npz',name) and '..' not in name and not name.startswith('/'))
   need(ident(root/name)==i)
   refs[name]=h
   if h in old:
    repo,key,inside=old[h]
    need(re.fullmatch(r'[a-zA-Z0-9_./-]+\.npz',inside) and '..' not in inside and not inside.startswith('/'))
    source.setdefault(repo,{})[key]=catalog[repo][key]
    objects[h]=[repo,key,inside]
   else:
    need(k in ('150expert','152-trials'),k)
    pending.setdefault(h,(root/name,i))
  stat[k]=[len(refs),sum(h in old for h in refs.values()),sum(v[0][4]*512 for v in selected.values()),sum(v[0][2] for v in selected.values())]
 need(sum(map(len,manifest.values()))==77672)
 print('split',stat,len(objects),len(pending),flush=True)
 archives={};rows=[];batch=0
 def pack(rows):
  name='objects-%03d.zip'%(len(archives)+1)
  temp=STAGE/(name+'.part')
  with zipfile.ZipFile(temp,'w')as arc:
   for h in rows:
    f,i=pending[h]
    path='npz/'+h+'.npz'
    info=zipfile.ZipInfo(path,(2027,1,2,0,0,0))
    data=local_bytes(f,h,i)
    arc.writestr(info,data)
    objects[h]=[DS,BASE+'/'+name,path]
  with zipfile.ZipFile(temp)as check:
   need(len(check.infolist())==len(rows))
   for h in rows:need(sha(check.read(objects[h][2]))==h)
  dest=STAGE/name
  need(not dest.exists() or dig(dest)==dig(temp))
  temp.replace(dest)
  archives[name]=[dig(dest),dest.stat().st_size]
 for h,(_,i) in sorted(pending.items()):
  rows.append(h);batch+=i[2]
  if batch>=460<<20:pack(rows);rows=[];batch=0
 if rows:pack(rows)
 need(set(objects)==set().union(*(set(d.values())for d in manifest.values())))
 proof={'files':manifest,'sources':source,'objects':objects,'new':archives.copy(),'docs':{k:REF+config for k,config in CONFIG.items()}}
 with zipfile.ZipFile(STAGE/'restore.zip','w')as z:
  z.writestr(zipfile.ZipInfo('restore.json',(2027,1,2,0,0,0)),json.dumps(proof,sort_keys=True,separators=(',',':')).encode(),compress_type=zipfile.ZIP_DEFLATED)
 summary="""# GAR drawer evaluation supplement

These are historical numeric evaluation snapshots. Training data and model selection are unchanged. The source directories include the old raw and guided evaluations, an expert baseline, performance trials and GAR170 style evaluation. The labels 150, 152 and 159 refer to the original evaluation directories.

Read restore.json inside restore.zip. files[group][relative_path] gives the original SHA256. objects[sha256] gives [ModelScope dataset, archive key, ZIP member]. Fetch each required archive once from master. Verify its SHA256 and byte count using sources[dataset][key] or new[filename] for local additions, then check each restored member against its hash. Copy it into group/relative_path. Keep duplicate paths even when their content is shared. The docs field links the corresponding original recipes.

|Group|Paths|Already archived|Original experiment|
|---|---:|---:|---|
"""
 for k,v in stat.items():summary+=f'|{k}|{v[0]}|{v[1]}|[Reference]({REF+CONFIG[k]})|\n'
 (STAGE/'README.md').write_text(summary)
 for name in ('restore.zip','README.md'):archives[name]=[dig(STAGE/name),(STAGE/name).stat().st_size]
 specs=dict(stats=stat,files=archives,unique=len(objects),added=len(pending),previous=len(objects)-len(pending),
            existing={repo:len(rows)for repo,rows in source.items()},new_payload=sum(i[2] for _,i in pending.values()))
 put(O/'data-plan.json',specs)
 return specs
def main():
 api=HubApi(endpoint=EP)
 need(ModelScopeConfig.get_user_info()[0]=='yutenjiNyamu' and api.get_cookies(cookies_required=True))
 def same(*,repo_id,repo_type,**kw):
  need(repo_id==DS and repo_type=='dataset')
  d=api.get_dataset(DS)
  need(d['Owner']==d['Namespace']==DS.split('/')[0] and d['Name']==DS.split('/')[1] and int(d['Id'])==248422 and d['Visibility']==5)
  return EP+'/datasets/'+DS
 same(repo_id=DS,repo_type='dataset')
 api.create_repo=same
 spec=make()
 def publish():
  now=tree(api)
  for name,record in spec['files'].items():
   key=BASE+'/'+name
   if key not in now:
    need(record not in now.values())
    print(time.strftime('%T'),'upload',key,flush=True)
    api.upload_file(repo_id=DS,repo_type='dataset',path_or_fileobj=str(STAGE/name),path_in_repo=key,
                    commit_message='Archive historical GAR evaluation '+name,disable_tqdm=True)
  live=tree(api)
  for name,(h,n)in spec['files'].items():
   key=BASE+'/'+name
   need(live[key][1]==n and (live[key][0]==h or name=='README.md'),name)
  return live
 live=retry(publish)
 put(O/'data-published.json',spec)
 def confirm(item):
  name,(h,n)=item
  def check():
   with requests.Session()as s:
    s.trust_env=False
    with s.get(URL+BASE+'/'+name,stream=True,timeout=(20,135))as r:
     need(r.status_code==200)
     m=hashlib.sha256();size=0
     for block in r.iter_content(2<<20):m.update(block);size+=len(block)
     need(size==n and m.hexdigest()==h)
  retry(check);print(time.strftime('%T'),'verified',name,flush=True)
 with ThreadPoolExecutor(4)as pool:list(pool.map(confirm,spec['files'].items()))
 put(O/'data-verified.json',spec)
 print('complete',spec['added'],flush=True)
if __name__=='__main__':
 with (O/'data.lock').open('a')as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  main()
