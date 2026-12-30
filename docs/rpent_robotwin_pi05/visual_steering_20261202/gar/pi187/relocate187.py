"""Relocate only the 76 previously inventoried rollout groups to home. Use a directory link at the old path."""
from pathlib import Path
import os,sys,time,json,shutil,fcntl,hashlib,collections
import pressure187 as p
R,G=p.R,p.G
HOME=Path.home().resolve()
TARGET=HOME/'gar-history-187'
EXPECTED='ced74324a04c594f5d01ef0bd6ccd951b566f80fcf44ce646efe1a9e7baa23bc'
check=p.require
def sha(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def save(x):
    f=R/'relocated187.json'
    tmp=f.with_suffix('.writing')
    tmp.write_text(json.dumps(x));tmp.replace(f)
def inside(q):
    check(q.is_relative_to(TARGET) and q.resolve()==q and q.stat().st_uid==os.getuid() and q.stat().st_dev==HOME.stat().st_dev)
def main(commit):
    check((R/'pause76').is_file() and not p.EVENT.exists())
    frozen=p.read(p.MAN)
    check(p.digest(frozen)==EXPECTED and len(frozen)==76 and p.read(p.STATE)['done']==0)
    pairs=list(p.paths())
    check(set(str(q)for q,z in pairs)==set(frozen) and sum(z['local_bytes']for q,z in pairs)==46640398336)
    check(G.stat().st_dev!=HOME.stat().st_dev and HOME.stat().st_uid==os.getuid())
    free=lambda:dict(data=shutil.disk_usage(G).free,home=shutil.disk_usage(HOME).free)
    check(free()['home']>100*2**30)
    print('groups',len(pairs),'files',sum(z['files']for _,z in pairs),'free',free(),flush=True)
    if not commit:return
    os.umask(0o077)
    TARGET.mkdir(exist_ok=True);inside(TARGET)
    info=R/'relocated187.json'
    state=p.read(info) if info.exists() else dict(before=free(),rows=[],time=time.time(),scope=EXPECTED)
    check(state['scope']==EXPECTED)
    for i,(src,z) in enumerate(pairs):
        dst=TARGET/src.relative_to(G)
        old=src.with_name('.A-archived187')
        if i<len(state['rows']):
            check(src.is_symlink() and src.resolve()==dst and not old.exists())
            continue
        check(not old.exists() and not old.is_symlink())
        rec=p.identify(src,z)
        check(p.digest(rec)==frozen[str(src)]['fingerprint'] and not p.s.busy([rec]))
        check(free()['home']>90*2**30)
        for d in reversed([dst]+[a for a in dst.parents if a.is_relative_to(TARGET)]):
            check(not d.is_symlink())
            d.mkdir(exist_ok=True); inside(d)
        for name in rec['dirs']:
            d=dst/name
            d.mkdir(exist_ok=True);inside(d)
        h=hashlib.sha256()
        for name,st in rec['files'].items():
            a=src/name;b=dst/name
            check(not b.is_symlink() and a.resolve()==a and p.s.identity(a)==st)
            if not b.exists():
                with a.open('rb')as fi,b.open('xb')as fo:shutil.copyfileobj(fi,fo,1024*1024)
                shutil.copystat(a,b)
            inside(b)
            check(p.s.identity(b)[2]==st[2])
            dig=sha(b)
            check(dig==sha(a))
            h.update(name.encode()+b'\0'+bytes.fromhex(dig))
        check(sum(1 for q in dst.rglob('*'))==len(rec['files'])+len(rec['dirs']))
        check(p.identify(src,z)==rec and not p.s.busy([rec]))
        link=src.with_name('.A-home187')
        link.symlink_to(dst,target_is_directory=True)
        src.rename(old)
        try:link.rename(src)
        except BaseException:
            old.rename(src);raise
        check(src.is_symlink() and src.resolve()==dst and old.resolve()==old and old.parent==src.parent)
        check(p.s.identity(old)==rec['stamp'])
        for name,st in rec['files'].items():
            check(p.s.identity(old/name)==st and (src/name).samefile(dst/name))
        for name in rec['files']:(old/name).unlink()
        for name in sorted(rec['dirs'],key=lambda x:x.count('/'),reverse=True):(old/name).rmdir()
        old.rmdir()
        state['rows'].append(dict(index=i,run=z['run'],files=z['files'],bytes=z['local_bytes'],tree=h.hexdigest()))
        state.update(last=time.time(),free=free())
        save(state)
        print('verified',i+1,z['run'],flush=True)
    check(len(state['rows'])==sum(src.is_symlink() and src.resolve()==TARGET/src.relative_to(G) for src,z in pairs)==76)
    state.update(complete=True,end=time.time(),after=free())
    save(state)
    print('complete',state['after'],flush=True)
if __name__=='__main__':
    with (R/'release76.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check(sys.argv[1:]in (['check'],['move']) and __debug__)
        main(sys.argv[1]=='move')
