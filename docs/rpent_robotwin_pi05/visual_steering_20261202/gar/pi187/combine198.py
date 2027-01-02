"""Resolve large partial matches by reading each archive and measuring SHA-256 of its members."""
from dedup198 import *
from early198 import FIRST
def complete(k):
 h,n=old[k]
 dest=D/(sha(k.encode())+'.json')
 if dest.exists():
  rec=read(dest);need(rec[:3]==[k,h,n]);return rec
 for attempt in range(5):
  try:
   print(time.strftime('%T'),'read',k,n,flush=True)
   with tempfile.TemporaryFile(dir=Path.home())as file:
    with requests.Session()as s:
     s.trust_env=False
     with s.get(URL+quote(k),stream=True,timeout=(15,105))as resp:
      need(resp.status_code==200)
      sig=hashlib.sha256()
      for blk in resp.iter_content(2<<20):file.write(blk);sig.update(blk)
    need(sig.hexdigest()==h and file.tell()==n)
    found={}
    with zipfile.ZipFile(file)as zz:
     for e in zz.infolist():
      pair=e.file_size,e.CRC
      if pair in idx and e.filename.endswith('.npz'):
       a=sha(zz.read(e))
       if a in idx[pair]:found[a]=e.filename
    put(dest,[k,h,n,found]);print(time.strftime('%T'),'verified',k,len(found),flush=True)
    return [k,h,n,found]
  except Exception as e:
   print('retry',type(e).__name__,k,flush=True)
   time.sleep(3+3*attempt)
 raise RuntimeError(k)
def gather():
 with ThreadPoolExecutor(5) as pool:
  rows=list(pool.map(complete,sorted(old)))
 prior=read(O/'first-catalog.json')
 result={h:[FIRST,k,n]for h,(k,n) in read(O/'guided.json').items()}
 for k,s,n,d in rows:
  for h,f in d.items():result.setdefault(h,[DS,k,f])
 put(O/'source-catalog.json',{FIRST:prior,DS:old})
 put(O/'existing.json',result)
 print('existing',len(result))
 for k in TREES:
  d=read(O/(k+'.json'));missing={h:i[2] for i,h,_ in d.values() if h not in result}
  print(k,len(d),sum(h in result for _,h,_ in d.values()),len(missing),sum(missing.values()))
if __name__=='__main__':gather()
