"""Extra space for the current two GAR 182 learners. No changes to the live trainer."""
from pathlib import Path
import fcntl,hashlib,json,os,re,sys,time,shutil
import space182 as s
G=s.GIB
A=s.A
OLD=A/'scratch-reviewed182.json'
ADD=A/'scratch-extra182.json'
LOG=A/'released182.jsonl'
TYPES=('early-arrow','old-arrow','normal152','old-vision','simulation-ablation')
def digest(raw):return hashlib.sha256(raw).hexdigest()
def encode(rows):return json.dumps(rows,sort_keys=True,separators=(',',':')).encode()
def require(value):
    if not value:raise ValueError('inventory or identity mismatch')
def inspect(label,kind,p):
    home=s.HOME
    require(kind in TYPES and label==('data' if kind=='simulation-ablation' else 'home'))
    require(p.resolve()==p and p.is_dir())
    stamp=s.identity(p)
    require(stamp[0]==(home if label=='home' else s.S).stat().st_dev)
    src={};files={}
    if kind.endswith('arrow'):
        require(p.parents[2]==home/'.cache/huggingface/datasets/parquet' and p.name==s.HASH)
        require(re.fullmatch('default-[a-f0-9]{16}',p.parents[1].name) and p.parent.name=='0.0.0')
        md=p/'dataset_info.json'
        require(md.resolve()==md)
        src['info']=s.identity(md)
        info=s.read(md)['download_checksums']
        require(len(info) in {1,2,5,50,100})
        for name,item in sorted(info.items()):
            f=Path(name)
            require(f.is_absolute() and f.suffix=='.parquet' and f.is_file())
            st=f.stat()
            require(st.st_size==item['num_bytes'] and st.st_size>0)
            src[name]=[st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns]
        paths=sorted(p.glob('*.arrow'))
        require(all(re.fullmatch(r'parquet-train(-\d+-of-\d+)?\.arrow',f.name) for f in paths))
    elif kind=='simulation-ablation':
        require(p.parent==s.S/'sim-261214' and p.name in ('accel59','accel61','accel64','accel66','accel67','accel71','accel72','accel75'))
        paths=sorted(x for x in p.rglob('*') if x.suffix in ('.npz','.npy') and not x.is_symlink())
    else:
        require(re.fullmatch('[0-9a-f]{64}',p.name))
        require(p.parent==home/('gar-kv-normal152' if kind=='normal152' else 'models/size-ranking-1207/vision-bank-v1'))
        # Keep the descriptions, remove only the regenerable tensor.
        paths=[p/('prefix.bf16' if kind=='normal152' else 'features.bf16')]
    for f in paths:
        require(f.is_file() and f.resolve()==f)
        x=s.identity(f);require(x[0]==stamp[0])
        files[str(f.relative_to(p))]=x
    require(files)
    return dict(root=str(p),label=label,kind=kind,stamp=stamp,sources=src,files=files,
                size=sum(x[-1]*512 for x in files.values()))
def prepare(frozen):
    """Compare against the earlier register before promoting a strict subset."""
    rows=[]
    for lab,kind,folder,n,size in frozen:
        p=Path(folder)
        r=inspect(lab,kind,p)
        if kind in ('normal152','old-vision'):
            other=['identity.json','ready'] if kind=='normal152' else ['verified.json']
            require(set(x.name for x in p.iterdir())==set(other)|set(r['files']))
            size-=sum(s.identity(p/x)[-1]*512 for x in other)
            n-=len(other)
        require(len(r['files'])==n and r['size']==size)
        rows.append(r)
    require(len(rows)==len({r['root'] for r in rows})==18)
    require(not s.busy(rows))
    require(not ({r['root'] for r in rows}&{r['root'] for r in s.read(OLD)}))
    return rows
def same(r):
    try:return inspect(r['label'],r['kind'],Path(r['root']))==r
    except (OSError,KeyError,ValueError,TypeError):return False
def available(rows,disk):
    rr=[r for r in rows if r['label']==disk and same(r)]
    busy=s.busy(rr)
    return [r for r in rr if r['root'] not in busy]
def stage_pid(pid):
    root=Path('/proc')/str(pid)
    require(pid>1 and root.stat().st_uid==os.getuid())
    return (root/'stat').read_text().split(') ',1)[1].split()[19]
def current(owner):
    leader,start=owner
    return str(s.read(A/'foreground.json')['pid'])==str(leader) and stage_pid(leader)==start and int((A/'run182.pid').read_text())==leader
def request(owner):
    """Only the original pressure points and original foreground owner."""
    if not current(owner) or any((A/k).exists()for k in ('hold.pipeline','hold.train','pause')):return None
    if not (A.parent/'multi181/pause').is_file():return None
    fg=s.read(A/'foreground.json')
    if fg.get('name') not in ('learn_joint','learn_single') or fg.get('entry')!='train182.py':return None
    mode=fg['name'].split('_')[1]
    q=s.read(s.S/'queue.json');pid=int((A/f'learn_{mode}.pid').read_text())
    if q.get('mode')!=mode or q.get('pid')!=pid or q.get('cards')!=[5,6] or q.get('order')!=s.read(A/'priority.json')['schedule']:return None
    stage=q['stage']
    if stage=='gar182_failure':
        if time.time()-q['time']<300 and s.home_error(q.get('error','')) and shutil.disk_usage(s.HOME).free<G:
            return mode,'home',G,pid,q['time']
        return None
    if shutil.disk_usage(s.S).free>=s.MIN_DATA:return None
    stage_pid(pid)
    proc=Path("/proc")/str(pid)
    if int((proc/"stat").read_text().split(") ",1)[1].split()[1])!=owner[0]:return None
    if not any(v.endswith(b"/train182.py") for v in (proc/"cmdline").read_bytes().split(b"\0")):return None
    if stage=='gar182_resource_wait':
        free=int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])/2**20
        if free>=q['need']:return mode,'data',s.MIN_DATA,pid,q['time']
    if stage=='gar182_train' and shutil.disk_usage(s.S).free<s.SAVE_FREE:
        job=s.S.parents[2]/'models/cabinet-clean-192'/('gar182-five' if mode=='joint' else 'gar182-drawer')
        f=job/'train143-0.json'
        k=s.read(f)['step']
        if q['at']<k<q['to'] and k%500==400 and f.stat().st_mtime>=q['time']:
            return mode,'data',s.SAVE_FREE,pid,k
    return None
def pick_more(rows,short):
    # At most ten groups on a device. Prefer the smallest sufficient sum, then fewer groups.
    from itertools import combinations
    if short<=0 or len(rows)>10:return None
    sizes=[r['size'] for r in rows]
    options=((sum(sizes[j]for j in ids),len(ids),ids) for n in range(1,len(rows)+1)
             for ids in combinations(range(len(rows)),n))
    best=min((pair for pair in options if pair[0]>=short),default=None)
    return rows[best[2][0]] if best else None
def extra_release(r,still):
    if not same(r) or s.busy([r]) or not still():return False
    root=Path(r['root'])
    for name,identity in r['files'].items():
        f=root/name
        require(f.resolve()==f and s.identity(f)==identity)
        f.unlink()
    return True
def service(owner,key,rows):
    mode,label,target,pid,stamp=key
    disk=s.S if label=='data' else s.HOME
    def free():return shutil.disk_usage(disk).free
    def still():return free()<target and request(owner)==key
    if not still():return
    with (A/'scratch182.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not still():return
        base=s.choices(label)
        # The learner is already serving small deficits, avoid racing it.
        if sum(x['size']for x,_ in base)>=target-free():return
        left=available(rows,label)
        while still():
            before=free()
            short=target-before
            if sum(x['size']for x,_ in base)+sum(x['size']for x in left)<short:return
            if base:
                row,src=min(base,key=lambda pair:pair[0]['size'])
                base.remove((row,src))
            else:
                row=pick_more(left,short)
                if row is None:return
                left.remove(row)
            with LOG.open('a')as log:
                def note(state):
                    print(json.dumps(dict(when=time.time(),mode=mode,disk=label,root=row['root'],state=state,
                      size=row['size'],free=free(),target=target,source='extra182')),file=log,flush=True)
                if not still():return
                note('needed')
                ok=extra_release(row,still) if 'kind'in row else still() and s.release(row,src)
                note('done' if ok else 'changed')
            if not ok or free()<=before:return
def load(sha):
    raw=ADD.read_bytes()
    require(digest(raw)==sha and digest(OLD.read_bytes())==s.REVIEW)
    return json.loads(raw)
def watch(sha,owner):
    rows=load(sha)
    with (A/'extra182.lock').open('a+')as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(current(owner))
        print('READY',os.getpid(),owner,sha,len(rows),flush=True)
        while True:
            try:
                if stage_pid(owner[0])!=owner[1]:break
                if int((A/'run182.pid').read_text())!=owner[0]:break
                if s.read(A/'foreground.json').get('name')in ('score_single','follow_single','complete'):break
                if shutil.disk_usage(s.S).free<s.MIN_DATA or shutil.disk_usage(s.HOME).free<G:
                    key=request(owner)
                    if key is not None:service(owner,key,load(sha))
            except (OSError,KeyError,ValueError,TypeError)as exc:
                if not (Path('/proc')/str(owner[0])).exists():break
                print(time.time(),type(exc).__name__,flush=True)
            time.sleep(10)
        print('END',time.time(),flush=True)
if __name__=='__main__':
    require(len(sys.argv)==4)
    watch(sys.argv[1],(int(sys.argv[2]),sys.argv[3]))
