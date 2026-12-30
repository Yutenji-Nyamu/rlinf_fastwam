"""Private 5-only check. Wait for the named 816 pilot's 5-release AND idle card."""
import sys,os,time,json,subprocess,fcntl,datetime
from pathlib import Path
DIR=Path(__file__).resolve().parent
M=DIR.parents[2];B=M.parent.parents[2]
H=M.parent/'handoff182'
A=H/'astra187/v2';R=H/'recover187'
sys.path.insert(0,str(B/'ops'))
from size_runtime import AP,environment
READ=lambda f:json.loads(f.read_bytes())if f.is_file()else {}
EARLIEST=datetime.datetime.fromisoformat('2026-12-30T11:30:00+08:00').timestamp()
LATE=EARLIEST+24*60
def status():
    info=subprocess.check_output(['nvidia-smi','-i','5','--query-gpu=uuid,memory.used','--format=csv,noheader,nounits'],text=True)
    uuid,mem=info.strip().split(', ')
    pids=subprocess.check_output(['nvidia-smi','-i','5','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).split()
    return uuid,int(mem),len(pids)
def free(q):return q[1]<512 and q[2]==0
def state():
    if (R/'pilot.done').exists()or(A/'card6.released').exists()or time.time()>LATE:return 'closed'
    v=READ(A/'card5.released')
    if not v or v.get('time',0)<EARLIEST:return 'pending'
    if v.get('pilot') is not True or v.get('side')!='pi':return 'closed'
    pr=READ(A/'progress.json')
    pid=pr.get('active',{}).get('0-816-x',0)
    proc=Path('/proc')/str(pid)/'cmdline'
    try:cmd=proc.read_bytes().split(b'\0') if pid and proc.is_file()else []
    except FileNotFoundError:return 'pending'
    if pr.get('pilot')is not True or b'0-816-x' not in cmd or not any(k.endswith(b'/live187.py')for k in cmd):return 'pending'
    return 'ready'
def run():
    cfg=environment(5)
    m=READ(Path(cfg['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))
    assert m['physical_gpu']==5 and int(m['mask'])==32 and cfg['CUDA_VISIBLE_DEVICES']=='5'
    cfg.update(PYTHONPATH=cfg['PYTHONPATH']+':'+str(B/'ops')+':'+str(M/'multi181'),
               HF_HUB_OFFLINE='1',SIM_TWIN_TASK=READ(M/'multi181/order.json')[4],
               EE187_OWNER=str(os.getpid()))
    assert not (DIR/'done.json').exists()
    print(time.ctime(),'waiting for approved 5-only interval',flush=True)
    while True:
        t=state()
        if t=='closed':print(time.ctime(),'No start. Window closed.');return
        if t=='ready':
            card=status()
            if free(card)and state()=='ready':break
        time.sleep(.4)
    assert m['gpu_uuid']==card[0]
    family='jit' if (DIR/'jit/cpu-ready.json').is_file() else 'ap'
    assert (DIR/family/'cpu-ready.json').is_file()
    cfg['EE187_FAMILY']=family
    started=time.time()
    events=dict(family=family,start=started,pilot=READ(A/'card5.released'),physical=5,
                available_MiB_used=card[1],compute_process_count=card[2],processes={})
    workers=[]
    with (DIR/'permit.json').open('x')as f:json.dump(dict(owner=os.getpid(),begin=started),f)
    try:
        for label,params in [('stock',['plan187.py','stock']),('fixed',['plan187.py','fixed']),('probe',['check187.py','probe','probe.json'])]:
            if state()!='ready':break
            cmd=[str(AP),'-Bu',str(DIR/params[0]),*params[1:]]
            with (DIR/(label+'.log')).open('xb')as log:
                p=subprocess.Popen(cmd,env=cfg,cwd=B/'rpent',stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
            workers.append((label,p))
            print(time.ctime(),label,p.pid,flush=True)
        for name,p in workers:
            try:p.wait(timeout=max(0,65-(time.time()-started)))
            except subprocess.TimeoutExpired:
                p.terminate()
                try:p.wait(timeout=5)
                except subprocess.TimeoutExpired:p.kill();p.wait()
            events['processes'][name]=p.returncode
    finally:
        for name,p in workers:
            if p.poll() is None:p.terminate();p.wait()
        events['elapsed']=time.time()-started
        for _ in range(12):
            now=status()
            if free(now):break
            time.sleep(.5)
        events.update(released=free(now),memory_MiB=now[1],remaining_processes=now[2],end=time.time())
        with (DIR/'done.json').open('x')as f:json.dump(events,f,indent=2)
        print(events,flush=True)
if __name__=='__main__':
    with (DIR/'inside.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
