"""Release exactly one confirmed historic evaluation group at a time below the existing prebuild floor."""
from pathlib import Path
import fcntl,hashlib,json,os,shutil,sys,time,collections
import shelf187,zipmap187
from shelf187 import R,M,G,read
sys.path.insert(0,str(M/'five182'))
import space182 as s
LIMIT=s.MIN_DATA
TAGS=['143','149A','152','154']
MAN=R/'release76.json'
STATE=R/'pressure76.json'
EVENT=R/'released76.jsonl'
def require(ok):
    if not ok:raise ValueError('scope, identity or receipt changed')
def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def paths():
    inv=read(R/'archive-check-local.json')
    meta=zipmap187.collect()['groups']
    pairs=[(tag,G/root/'rollouts'/i['key']/'formal/A',i)for tag,root in zip(TAGS,shelf187.parts)for i in inv['groups'][tag]['groups']]
    require(len(pairs)==len(meta)==76 and len(set(p for _,p,_ in pairs))==76)
    for (tag,p,i),z in zip(pairs,meta):
        require(z['run']==tag and i['skipped']==0 and z['local_bytes']==i['size'] and z['files']==i['files'])
        require(p.parent.parent.parent==G/shelf187.parts[TAGS.index(tag)]/'rollouts' and p.parent.parent.name not in ('.','..'))
        yield p,z
def identify(p,z):
    require(p.resolve(strict=True)==p and p.is_dir() and p.stat().st_dev==G.stat().st_dev)
    dirs={};files={}
    for child in sorted(p.rglob('*')):
        ident=s.identity(child)
        require(ident[0]==G.stat().st_dev)
        (dirs if child.is_dir() else files)[child.relative_to(p).as_posix()]=ident
    require(len(files)==z['files'] and sum(i[4]*512 for i in files.values())==z['local_bytes'])
    return dict(root=str(p),stamp=s.identity(p),files=files,dirs=dirs,archive=z)
def freeze(authorized):
    require(len(authorized)==76)
    frozen={}
    for p,z in paths():
        require(authorized[str(p)]==[z['files'],z['local_bytes']])
        row=identify(p,z)
        frozen[str(p)]=dict(fingerprint=digest(row),zip=z['sha256'],size=z['local_bytes'])
    if MAN.exists():require(read(MAN)==frozen)
    else:
        with MAN.open('x')as buf:json.dump(frozen,buf)
    return digest(frozen)
def pick(left,free):
    if free>=LIMIT:return None
    return next(iter(left),None)
def work(h,once=False):
    frozen=read(MAN);require(digest(frozen)==h and LIMIT==23*2**30)
    pairs=list(paths())
    require(set(frozen)==set(str(x)for x,z in pairs))
    free=lambda:shutil.disk_usage(G).free
    rows=[json.loads(x)for x in EVENT.read_text().splitlines()] if EVENT.exists()else []
    skip={r['key']for r in rows if r['state']=='done'}
    def note(z,phase):
        with EVENT.open('a') as f:
            f.write(json.dumps(dict(at=time.time(),state=phase,key=z['archive'],digest=z['sha256'],free=free()))+'\n')
            f.flush();os.fsync(f.fileno())
    while not (R/'pause76').exists():
        pending=[(p,z)for p,z in pairs if z['archive'] not in skip]
        state=dict(time=time.time(),pid=os.getpid(),threshold=LIMIT,pending=len(pending),free=free(),done=len(skip),
                   bytes_left=sum(z['local_bytes']for _,z in pending),scope=h,action='standby')
        if pick(pending,state['free']) and not once:
            for p,z in pending:
                if free()>=LIMIT:break
                try:
                    r=identify(p,z)
                    require(digest(r)==frozen[str(p)]['fingerprint'])
                    if s.busy([r]):continue
                    if free()>=LIMIT or (R/'pause76').exists():break
                    note(z,'start')
                    for rel,i in r['files'].items():
                        f=p/rel
                        require(f.resolve()==f and s.identity(f)==i)
                        f.unlink()
                    # Keep the empty directory tree. No recursive removal.
                    note(z,'done');skip.add(z['archive']);state['action']='one_group';break
                except (OSError,ValueError,KeyError)as e:
                    state.setdefault('blocked',[]).append((z['archive'],type(e).__name__))
        if once:
            print(state,'single-group test',pick(pending,LIMIT-1)[1]['local_bytes'],pick(pending,LIMIT))
            return
        tmp=STATE.with_suffix('.tmp')
        tmp.write_text(json.dumps(state));tmp.replace(STATE)
        if not pending:break
        time.sleep(20)
if __name__=='__main__':
    with (R/'release76.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(len(sys.argv)==3 and sys.argv[1]in ('check','watch') and __debug__)
        work(sys.argv[2],sys.argv[1]=='check')
