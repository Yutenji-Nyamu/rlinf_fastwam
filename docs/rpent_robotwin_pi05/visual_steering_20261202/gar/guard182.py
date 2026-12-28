"""Retry only the current learner inside the existing foreground owner. No new scheduler or daemon."""
from pathlib import Path
import bisect,fcntl,os,re,shutil,time
from build182 import A,W,M,JOBS,read,write
from budget182 import saved,length
from guard176 import wait_time
from maps174 import available
from rescue166 import memory_error
from handoff158 import Q
from eval182 import idle
import space182

def transient(code,log):
    if code in (-9,137):return True
    return memory_error(log) or bool(re.search(
        r'No space left on device|Disk quota exceeded|ActorDiedError|WorkerCrashedError|OutOfDiskError|'
        r'exit -9\b|exit 137\b|not exclusively available|CUDA driver error: out of memory|'
        r'Watchdog caught collective operation timeout|NCCL.*timed out',log,re.I))
def responsible(mode,child):
    q=read(Q)
    if (A/'hold.train').exists() or (A/'hold.pipeline').exists():return False
    if not (M/'multi181/pause').is_file():return False
    if q.get('cards')!=[5,6] or q.get('order')!=read(A/'priority.json')['schedule']:return False
    if q.get('pid')==os.getpid():return q.get('stage')=='gar182_learn_'+mode
    return q.get('pid')==child and q.get('mode')==mode and q.get('stage') in {
        'gar182_resource_wait','gar182_prefill','gar182_train','gar182_resume_cached','gar182_restore','gar182_failure','gar182_trained'}
def free(mode,step):
    # If the parent was killed, let any surviving child finish before rechecking its receipt.
    deck=W/mode
    part=bisect.bisect_right(read(deck/'draws32.json')['edges'],step)-1
    need=read(deck/'active'/f'32-{part}'/'map.json')['gib']+96
    if available()<need:return False
    parent=deck.parent.parent/f'train182-{mode}-32-12'
    token=os.fsencode(parent/'train142.py')
    for cmd in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            if cmd.stat().st_uid==os.getuid() and token in cmd.read_bytes().split(b'\0'):return False
        except OSError:continue
    with (Q.parent/'owner.lock').open('a+')as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return False
    try:idle()
    except RuntimeError:return False
    if shutil.disk_usage(JOBS).free<space182.MIN_DATA:return space182.room(mode,'data')
    return True
def confirmed(job,mode):
    k=saved(job,mode)
    if k:
        ck=job/'checkpoints'/f'global_step_{k}'
        check=[ck/'size_policy.json',ck/'actor/model_state_dict/full_weights.pt']
        check.extend(ck/'actor/local_shard_checkpoint'/f'checkpoint_rank_{r}.pt' for r in (0,1))
        if sum(f.stat().st_size for f in check)!=read(ck/'size_complete.json')['bytes']:
            raise ValueError('Mismatched size in latest resume record')
    return k
def run(mode,start):
    if mode=='single' and (A/'replacement185.json').is_file():
        from switch185 import replace
        replace()
        raise RuntimeError('Unexpected return from replacement stage')
    target=length(mode);job=JOBS/('gar182-five' if mode=='joint' else 'gar182-drawer')
    path=A/f'learn_{mode}.log'
    last=-1;count=0;tries=0
    while True:
        before=path.stat().st_size if path.exists() else 0
        child,rc=start()
        if rc==0:return 0
        with path.open('rb')as f:
            f.seek(max(before,path.stat().st_size-50000))
            msg=f.read().decode(errors='replace')
        if not transient(rc,msg):return rc
        while responsible(mode,child):
            k=confirmed(job,mode)
            if k==target:return 0
            if space182.home_error(msg):
                space182.room(mode,'home',msg)
                msg=''
            count,delay=wait_time(k,last,count)
            last=k;tries+=1
            row=dict(at=k,retry=tries,delay=delay,mode=mode,child=child,status=rc,time=time.time())
            write(A/f'retry-{mode}.json',row);print('Retry learner',row,flush=True)
            time.sleep(delay)
            while responsible(mode,child) and not free(mode,k):time.sleep(30)
            if not responsible(mode,child):break
            if confirmed(job,mode)!=k:continue
            break
        if not responsible(mode,child):raise InterruptedError('Training paused or another owner took over')
