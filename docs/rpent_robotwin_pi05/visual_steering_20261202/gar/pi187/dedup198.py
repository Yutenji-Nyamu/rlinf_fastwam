"""Match prior ModelScope GAR archives to original numeric snapshots, byte for byte."""
from vault198 import *
import requests,struct,threading
from urllib.parse import quote
cold=Path('/data2')/Path.home().name
URL=EP+'/datasets/'+DS+'/resolve/master/'
allfiles=read(O/'datasets.json')
old={k:v for k,v in allfiles.items() if re.match('evaluation/gar(143|152|163|170|173|174)',k) and k.endswith('.zip')}
bylen={v[1]:k for k,v in old.items()}
need(len(old)==len(bylen))
loc={}
for root in [G/'archive170',G/'archive143',cold/'gar173-eval',cold/'gar163-eval',cold/'gar-cold168',cold/'gar180-eval',G/'eval152',G/'eval143']:
 for f in root.rglob('*.zip'):
  if f.stat().st_size in bylen:loc[bylen[f.stat().st_size]]=f
idx={}
for k in TREES:
 for n,(i,h,c) in read(O/(k+'.json')).items():idx.setdefault((i[2],c),set()).add(h)
def http(k,n,pos,end):
 with requests.Session() as s:
  s.trust_env=False
  with s.get(URL+quote(k),headers={'Range':f'bytes={pos}-{end}'},timeout=(15,65),stream=True)as r:
   need(r.status_code==206 and r.headers['Content-Range']==f'bytes {pos}-{end}/{n}',k)
   raw=r.content;need(len(raw)==end-pos+1)
   return raw
D=O/'verified-index'
D.mkdir(exist_ok=True)
def one(k):
 h,n=old[k]
 dest=D/(sha(k.encode())+'.json')
 if dest.is_file():
  obj=read(dest);need(obj[:3]==[k,h,n]);return obj
 out={}
 def collect(ff,z,shift=0):
  for e in z.infolist():
   pair=e.file_size,e.CRC
   if pair not in idx or not e.filename.endswith('.npz'):continue
   if ff is None:
    start=e.header_offset+shift
    blk=http(k,n,start,min(start+e.compress_size+1023,n-1))
    fd=io.BytesIO(blk);e.header_offset=0
    z.fp=fd
    data=z.read(e)
   else:data=z.read(e)
   a=sha(data)
   if a in idx[pair]:out[a]=e.filename
 if k in loc:
  f=loc[k];need(dig(f)==h,k)
  with zipfile.ZipFile(f)as z:collect(f,z)
 else:
  tail=http(k,n,n-22,n-1)
  m,d,b,t,c,length,off,extra=struct.unpack('<4s4H2IH',tail)
  need(m==b'PK\x05\x06' and off+length==n-22 and length<16<<20)
  with zipfile.ZipFile(io.BytesIO(http(k,n,off,n-1)))as z:
   need(len(z.infolist())==c)
   if sum((e.file_size,e.CRC) in idx for e in z.infolist())>64:
    print('large match',k,flush=True)
    raise RuntimeError(k)
   collect(None,z,off)
 v=[k,h,n,out]
 put(dest,v)
 print('local' if k in loc else 'range',k,len(out),flush=True)
 return v
def safe(k):
 for t in range(3):
  try:return one(k)
  except Exception as e:
   print('check',k,type(e).__name__,str(e).split('http')[0][:55],flush=True)
   if isinstance(e,RuntimeError):break
   time.sleep(1+t)
if __name__=='__main__':
 print(len(loc),len(old),'missing',collections.Counter(k.split('/')[1] for k in old if k not in loc),flush=True)
 with ThreadPoolExecutor(4)as ex:
  rows=list(ex.map(safe,sorted(old,key=lambda k:(not k.startswith(('evaluation/gar170','evaluation/gar173')),k))))
 print('confirmed archives',sum(r is not None for r in rows),'full reads pending',rows.count(None),flush=True)
 # combine198 also joins the legacy guided dataset. Only that step can publish existing.json.
