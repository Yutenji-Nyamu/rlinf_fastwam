"""Aggregate only local byte counts and remote repo digests, without modifying any archive."""
from pathlib import Path
import os,sys,collections,json,time
R=Path(__file__).resolve().parent
M=R.parent;G=M.parent
read=lambda p:json.loads(p.read_bytes())
parts=['one-selection143','one-selection149a','style-selection152','style-selection152/extension154']
def check():
    out={};nodes={}
    for tag,root in zip(['143','149A','152','154'],parts):
        items=sorted((G/root/'rollouts').glob('*/formal/A'))
        groups=[];kk=collections.Counter()
        for d in items:
            files=0;size=0;skip=0
            for sub,dr,ff in os.walk(d):
                for f in ff:
                    file=Path(sub)/f
                    s=file.lstat()
                    if s.st_uid!=os.getuid() or file.is_symlink() or s.st_nlink!=1:skip+=1;continue
                    k=('input-*.npz' if f.startswith('input-')and f.endswith('.npz')else f if f in ['review142.mp4','scorer.npz','terminal142.npz','executed142.npz','initial.png','final.png']else 'other')
                    nodes[(s.st_dev,s.st_ino)]=tag
                    kk[k]+=s.st_blocks*512;size+=s.st_blocks*512;files+=1
            groups.append(dict(key=d.parents[1].name,files=files,size=size,skipped=skip,seeds=len(list(d.glob('seed-*')))))
        out[tag]=dict(groups=groups,files=sum(z['files']for z in groups),bytes=sum(kk.values()),by_type=kk)
    opened=0
    for p in Path('/proc').glob('[0-9]*'):
        try:
            if p.stat().st_uid!=os.getuid():continue
            for fd in (p/'fd').iterdir():
                try:s=fd.stat()
                except OSError:continue
                if (s.st_dev,s.st_ino)in nodes:opened+=1
        except OSError:continue
    return dict(groups=out,open_by_self=opened)
def remote():
    from modelscope.hub.api import HubApi
    a=HubApi()
    one=read(M/'eval-published146.json')
    sets=read(M/'archived154.json'),read(M/'archived163.json')
    wanted={k:v for k,v in one['hashes'].items() if k.endswith('.zip')}
    for s in sets:
        for k,v in s['files'].items():
            if k.endswith('.zip'):wanted[s['version']+'/'+k]=v['sha256']
    print('wanted',len(wanted),flush=True)
    found={}
    for i in range(1,121):
        rows=a.get_dataset_files(repo_id=one['repo'],page_number=i,page_size=100)
        if not rows:break
        if i==1:print('keys',rows[0].keys(),flush=True)
        for e in rows:
            k=e['Path'].strip('/')
            if k in wanted:
                found[k]={'match':e.get('Sha256')==wanted[k],'size':e.get('Size'),'wanted':wanted[k],'digest':e.get('Sha256')}
        if len(found)==len(wanted)or len(rows)<100:break
    return dict(repo=one['repo'],found=found,missing=sorted(set(wanted)-set(found)))
if __name__=='__main__':
    for op in sys.argv[1:]:
        d=check()if op=='local'else remote()
        (R/('archive-check-'+op+'.json')).write_text(json.dumps(d))
        print('done',op,flush=True)
