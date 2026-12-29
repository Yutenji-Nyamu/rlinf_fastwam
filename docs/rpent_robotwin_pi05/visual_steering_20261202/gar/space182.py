"""Mark replaceable files only. Relief is callable from the two learners, never by a timer."""
from pathlib import Path
import fcntl,hashlib,json,os,re,stat,time,shutil
A=Path(__file__).resolve().parent
S=A.parents[3]
HOME=Path.home()
GIB=2**30
LIST=A/'scratch-reviewed182.json'
LEDGER=A/'released182.jsonl'
RAW={'88a939b9a3989e6c':'slot3-training/marked-clean50',
     'b15d91777826db9d':'cabinet-priority/aligned','e4bb5828704aed3c':'cabinet-priority/aligned-v2'}
HASH='9c460aabd2aa27d1496e5e38d2060760561f0ac2cd6a110134eefa5b3f153b8d'
def read(f):return json.loads(f.read_bytes())
def roots():
    for case,base in RAW.items():
        yield 'home',HOME/'.cache/huggingface/datasets/parquet'/('default-'+case)/'0.0.0'/HASH,S/base
    yield 'home',HOME/'.cache/huggingface/datasets/parquet/default-c10572fc068485b7/0.0.0'/HASH, (
        S.parents[2]/'datasets/robotwin2/canonical/blocks-ranking-size-aloha-clean50-20261023')
    for old in ['accel59','accel60','accel61','accel64','drawer57','profile58','run-1797244597746264452']:
        area=S/'sim-261214'/old
        for name,leaf in [('texturecache','xdg/ov'),('GLCache','kit/cache/nv_shadercache')]:
            for root in sorted(area.rglob(name)):
                if str(root).endswith('/'+leaf+'/'+name):yield 'data',root,None
def identity(p):
    st=p.lstat()
    if st.st_uid!=os.getuid() or not(stat.S_ISDIR(st.st_mode)or (stat.S_ISREG(st.st_mode)and st.st_nlink==1)):
        raise ValueError('foreign, linked or non-regular')
    return [st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_blocks]
def inspect(label,root,original):
    if root.resolve()!=root or not root.is_dir():raise ValueError('redirected')
    device=(HOME if label=='home'else S).stat().st_dev
    d=identity(root)
    if d[0]!=device:raise ValueError('volume changed')
    files={};dirs={};sources={}
    for p in sorted(root.rglob('*')):
        x=identity(p)
        if x[0]!=device:raise ValueError('mount point')
        key=p.relative_to(root).as_posix()
        if p.is_dir():dirs[key]=x;continue
        if original:ok=p.name=='dataset_info.json'or p.suffix=='.arrow'
        elif root.name=='GLCache':ok=p.suffix in {'.toc','.bin'}
        else:ok=p.name=='_cache.json' or re.search(r'\.ovtex\.(?:[0-9]+|desc)$',p.name)
        if not ok:raise ValueError('unknown file')
        files[key]=x
    if original:
        if dirs or len(files)!=(12 if 'blocks-ranking-' in original.name else 11):raise ValueError('unexpected dataset')
        info=read(root/'dataset_info.json')['download_checksums']
        expected={str(original/'data'/'chunk-000'/f'episode_{i:06}.parquet')for i in range(50)}
        if set(info)!=expected:raise ValueError('original unavailable')
        for name in sorted(expected):
            f=Path(name);st=f.stat()
            if f.resolve()!=f or not f.is_file() or st.st_size!=info[name]['num_bytes']:raise ValueError('source changed')
            sources[f.name]=[st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns]
    if not files:raise ValueError('empty')
    return dict(label=label,root=str(root),stamp=d,files=files,dirs=dirs,sources=sources,
                size=sum(row[-1]*512 for row in files.values()))
def exited_zombie(proc):
    # Linux /proc/PID/stat field 3. The parenthesized command may contain ')' and spaces.
    try:
        pid_comm,sep,rest=(proc/'stat').read_bytes().rpartition(b') ')
    except OSError:
        return False
    return bool(sep and pid_comm.startswith(proc.name.encode()+b' (') and rest.startswith(b'Z '))
def busy(groups):
    used=set();index={(x[0],x[1]):r['root']for r in groups for x in r['files'].values()}
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if proc.stat().st_uid!=os.getuid():continue
            for file in (proc/'fd').iterdir():
                try:z=file.stat()
                except FileNotFoundError:continue
                key=index.get((z.st_dev,z.st_ino))
                if key:used.add(key)
            info=(proc/'maps').read_bytes()+(proc/'cmdline').read_bytes()
            for r in groups:
                if os.fsencode(r['root'])in info:used.add(r['root'])
        except (FileNotFoundError,ProcessLookupError,NotADirectoryError):continue
        except PermissionError:
            if exited_zombie(proc):continue
            # Some login services are non-dumpable. An unreadable user application blocks relief.
            try:comm=(proc/'comm').read_text().strip()
            except (FileNotFoundError,ProcessLookupError):continue
            if comm not in {'sshd','(sd-pam)'}:raise
    return used
def mark():
    rows=[inspect(*x)for x in roots()]
    if len(set(x['root']for x in rows))!=50:raise ValueError('candidate inventory changed')
    text=json.dumps(rows,sort_keys=True,separators=(',',':')).encode()
    if LIST.is_file():
        if LIST.read_bytes()!=text:raise ValueError('new review required')
    else:
        with LIST.open('xb')as file:file.write(text)
    print(hashlib.sha256(text).hexdigest())
    for label in ('data','home'):
        rr=[r for r in rows if r['label']==label]
        print(label,len(rr),sum(len(x['files'])for x in rr),sum(x['size']for x in rr)/GIB)
    print('in use',len(busy(rows)))
def pick(groups,short):
    if short<=0 or sum(g['size']for g in groups)<short:return None
    candidates=[g for g in groups if g['size']>=short]
    return min(candidates,key=lambda g:g['size']) if candidates else max(groups,key=lambda g:g['size'])

REVIEW='3b5645a7cd10b941dd52e0edc041bfc56d3d6d85e333d39405d6ef95864c9d62'
MIN_DATA=23*GIB
SAVE_FREE=9*GIB
def authorized(mode):
    if mode=='x185':
        fg=read(A/'foreground.json');q=read(S/'queue.json')
        return (fg.get('name')=='x185_wait' and q.get('stage')=='gar182_x185_wait'
          and os.getpid()==q.get('pid')==fg.get('pid')==int((A/'run182.pid').read_text())
          and q.get('order')==read(A/'priority.json')['schedule'] and q.get('cards')==[5,6]
          and (A.parent/'multi181/pause').is_file() and (A/'replacement185.json').is_file()
          and not any((A/k).exists() for k in ('hold.train','hold.pipeline','pause','hold.eval')))
    if mode not in ('joint','single') or any((A/s).exists()for s in ('hold.train','hold.pipeline','pause')):return False
    if not (A.parent/'multi181/pause').is_file():return False
    fg=read(A/'foreground.json');q=read(S/'queue.json')
    leader=int((A/'run182.pid').read_text());child=int((A/f'learn_{mode}.pid').read_text())
    if os.getpid() not in (leader,child):return False
    if fg.get('name')!='learn_'+mode or fg.get('entry')!='train182.py' or fg.get('pid')!=leader:return False
    if q.get('cards')!=[5,6] or q.get('order')!=read(A/'priority.json')['schedule']:return False
    if q.get('pid')==leader:return q.get('stage')=='gar182_learn_'+mode
    return q.get('pid')==child and q.get('mode')==mode and q.get('stage') in {
        'gar182_resource_wait','gar182_prefill','gar182_train','gar182_resume_cached','gar182_restore','gar182_failure'}
def home_error(message):
    # Require a home filename on the failing line, not a home library in the traceback.
    return any('No space left on device' in s and str(HOME)+'/' in s for s in message.splitlines())
def choices(label):
    buf=LIST.read_bytes()
    if hashlib.sha256(buf).hexdigest()!=REVIEW:raise ValueError('unreviewed list')
    live={(kind,str(root)):src for kind,root,src in roots()}
    good=[]
    for row in json.loads(buf):
        if row['label']!=label or (label,row['root'])not in live:continue
        src=live[label,row['root']]
        try:
            if inspect(label,Path(row['root']),src)==row:good.append(row)
        except (ValueError,KeyError,OSError):continue
    used=busy(good)
    return [(r,live[label,r['root']])for r in good if r['root']not in used]
def release(row,src):
    root=Path(row['root'])
    if inspect(row['label'],root,src)!=row or busy([row]):return False
    # Keep directories. No glob removal, symlink following, or recursive tree deletion.
    for rel,stamp in row['files'].items():
        p=root/rel
        if p.resolve()!=p or identity(p)!=stamp:raise ValueError('identity changed')
        p.unlink()
    return True
def room(mode,label,message='',*,saving=False):
    if label=='data':disk,need=S,SAVE_FREE if saving else MIN_DATA
    elif label=='home' and home_error(message):disk,need=HOME,GIB
    else:return False
    def free():return shutil.disk_usage(disk).free
    if free()>=need:return True
    try:
        if not authorized(mode):return False
        with (A/'scratch182.lock').open('a+')as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            left=choices(label)
            while (before:=free())<need:
                row=pick([r for r,_ in left],need-before)
                if not row or not authorized(mode):return False
                src=next(src for r,src in left if r==row)
                left=[pair for pair in left if pair[0]!=row]
                if free()>=need:break
                with LEDGER.open('a')as f:
                    def note(state):
                        print(json.dumps(dict(when=time.time(),mode=mode,disk=label,state=state,
                              root=row['root'],size=row['size'],free=free(),target=need)),file=f,flush=True)
                    note('needed')
                    if free()>=need or not authorized(mode):break
                    if not release(row,src):note('changed');continue
                    note('done')
                if free()<=before:break
            return free()>=need
    except (OSError,ValueError,KeyError,TypeError)as exc:
        print('No cache relief',type(exc).__name__,flush=True);return False
def before_save(mode,job,previous):
    # The two ranks write steps at multiples of 100. A single new snapshot needs 7.75 GiB.
    try:
        if shutil.disk_usage(job).free>=SAVE_FREE:return previous
        step=read(job/'train143-0.json')['step']
        if step!=previous and step%500==400:
            room(mode,'data',saving=True)
            return step
    except (OSError,KeyError,TypeError,ValueError):pass
    return previous
if __name__=='__main__':mark()
