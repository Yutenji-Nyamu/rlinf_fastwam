"""Replace the pending drawer stage on the existing foreground owner. No separate GPU scheduler."""
from pathlib import Path
import fcntl,json,os,sys,subprocess,time,shutil,contextlib
A=Path(__file__).resolve().parent
M=A.parent
H=M.parent/'handoff182'
R=M/'baseline183'
X=M/'x185'
Y=H/'x185'
sys.path[:0]=[str(A),str(M)]
from eval182 import Q,read,save,idle,JOBS
from guard182 import transient,confirmed
from guard176 import wait_time

def receipts():
    joint=H/'joint'
    assert read(joint/'scores/done.json')['rollouts']==5760
    assert read(joint/'follow/done.json')['checkpoints']==read(JOBS/'gar182-five/retention118.json')['evaluation']
    assert confirmed(JOBS/'gar182-five','joint')==200000
    assert not (JOBS/'gar182-drawer/retention118.json').exists()

def owner():
    me=os.getpid()
    assert read(A/'replacement185.json')['target']=='x185'
    assert int((A/'run182.pid').read_text())==me and read(A/'foreground.json')['pid']==me
    assert read(Q)['stage'].startswith('gar182_') and (M/'multi181/pause').exists()
    assert not any((A/k).exists()for k in ('hold.train','hold.pipeline','hold.eval','pause'))

def stage(name,**kwargs):
    owner()
    d=dict(name=name,pid=os.getpid(),entry='switch185.py',local=time.strftime('%m-%d %H:%M:%S'),time=time.time(),**kwargs)
    save(A/'foreground.json',d)
    with (A/'foreground.jsonl').open('a') as f:print(json.dumps(d),file=f)
    save(Q,dict(d,stage='gar182_'+name,cards=[5,6],order=read(A/'priority.json')['schedule']))
    print(d,flush=True)

@contextlib.contextmanager
def exclusive():
    with (Q.parent/'owner.lock').open('a+')as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        owner()
        idle()
        yield
        idle()

def invoke(label,script,args,env=None):
    path=Y/(label+'.log')
    cfg=dict(os.environ,PYTHONPATH='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
             MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='5,6',GAR_RECORD_SPP='8')
    cfg.update(env or {})
    with path.open('ab') as f:
        offset=f.tell()
        proc=subprocess.Popen([sys.executable,'-Bu',str(script),*args],cwd=script.parent,
                env=cfg,stdin=subprocess.DEVNULL,stdout=f,stderr=f)
        (Y/(label+'.pid')).write_text(str(proc.pid))
        rc=proc.wait()
    with path.open('rb')as f:
        f.seek(max(offset,path.stat().st_size-24000));tail=f.read().decode(errors='replace')
    return rc,tail

def done(mode):
    p={'probe':Y/'probe.json','train':Y/'run/done.json','eval':Y/'eval/step-060000/done.json'}[mode]
    if not p.is_file():return False
    r=read(p)
    if mode=='probe':return r.get('passed') is True
    if mode=='train':return r.get('step')==60000 and (Y/'run/step-060000.pt').is_file()
    return r.get('rollouts')==4800 and r.get('groups')==778

def capacity(mode):
    need=23 if mode!='eval' else 20
    while True:
        owner()
        free=shutil.disk_usage(Y).free/2**30
        mem=int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])/2**20
        if mem>=(400 if mode=='train' else 96) and free>=need:return
        stage('x185_wait',mode=mode,free=free,need=need,mem=mem)
        if free<need:
            from space182 import room
            try:room('x185','data')
            except OSError as exc:print('space inspection deferred',type(exc).__name__,flush=True)
        time.sleep(30)

def runx(mode):
    n=0;last=-1
    while not done(mode):
        capacity(mode)
        stage('x185_'+mode,attempt=n+1)
        if mode=='eval':
            rc,msg=invoke(mode,X/'eval185.py',[])
        else:
            with exclusive():rc,msg=invoke(mode,X/'train185.py',[mode])
        if not rc and done(mode):break
        if 'X185_CAPACITY_EXHAUSTED' in msg or rc==0 or not transient(rc,msg):
            raise RuntimeError((mode,rc,msg[-800:]))
        progress=max([int(p.stem.split('-')[1]) for p in (Y/'run').glob('step-??????.pt')]+[0])
        n,delay=wait_time(progress,last,n);last=progress
        stage('x185_retry',mode=mode,status=rc,checkpoint=progress,retry=n,delay=delay)
        time.sleep(delay)

def replace():
    owner();receipts();Y.mkdir(exist_ok=True)
    # The original single-task call is intercepted before start(). The two 183 checks use
    # its unmodified boundary receipt and restore the original training source themselves.
    if not (R/'fitO1/returned.json').is_file():
        with exclusive():rc,msg=invoke('ora',R/'after183.py',['run','fitO1'])
        if rc or not (R/'fitO1/returned.json').is_file():raise RuntimeError(('ora',rc,msg[-420:]))
    if (R/'blindrun185.py').is_file() and (R/'blind185.armed').exists():
        stage('review185')
        with exclusive():rc,_=invoke('review',R/'blindrun185.py',['run'])
        print('review status',rc,flush=True)
    stage('x185_preflight')
    while not (X/'released185.json').is_file():
        time.sleep(20);owner()
    verify()
    for mode in ('probe','train','eval'):runx(mode)
    receipts()
    assert all(done(k)for k in ('probe','train','eval'))
    stage('research_done',replacement='x185')
    with (Y/'tail.log').open('ab')as log:
        subprocess.Popen([sys.executable,'-Bu',str(A/'switch185.py'),'tail'],cwd=A,
                         stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
    raise SystemExit(0)

def verify():
    import hashlib
    manifest=read(X/'released185.json')
    assert read(Y/'prepared.json')['version']==185
    assert {'train185.py','eval185.py','xmodel.py'}<=set(manifest)
    for k,h in manifest.items():
        assert Path(k).name==k and hashlib.sha256((X/k).read_bytes()).hexdigest()==h,k

def tail():
    import tail182 as t
    def eligible():
        if read(Q)['stage']!='gar182_research_done' or read(A/'foreground.json').get('replacement')!='x185':return False
        receipts()
        return all(done(k)for k in ('probe','train','eval')) and not any(A.glob('hold.*')) and t.prior() in (
            'queued_blocked_native_vulkan_and_assets','finished','complete','completed')
    with (A/'tail.lock').open('a+')as f:fcntl.flock(f,fcntl.LOCK_EX)
    t.eligible=eligible
    if eligible():t.handoff()

if __name__=='__main__':
    if sys.argv[1]=='tail':tail()
    elif sys.argv[1]=='check':
        assert read(A/'priority.json')['cards']==[5,6]
        print('route ready',read(Q)['stage'],[done(k)for k in ('probe','train','eval')])
    else:raise ValueError('check or tail')
