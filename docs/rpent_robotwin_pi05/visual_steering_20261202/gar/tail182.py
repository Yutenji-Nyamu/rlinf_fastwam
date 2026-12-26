"""Single tail of the authorized experiment queue. A reservation only drains the low-priority scan."""
from pathlib import Path
import fcntl,json,os,time,sys
A=Path(__file__).resolve().parent;M=A.parent;G=M.parent
D=M/'multi181';W=G/'handoff182';B=G.parents[2]
sys.path[:0]=[str(D),str(M),str(B/'ops')]
from handoff158 import Q
import queue181 as scan
from size_official_cohort import read,save
PREVIOUS=B/'terminal-grpo-queue.json'
PAUSE=D/'pause'
def permitted(main,finished,receipts,previous,hold):
    return (main=='gar182_research_done' and finished=='research_done'
            and receipts==[5760,3,1152,3] and not hold
            and previous in ('queued_blocked_native_vulkan_and_assets','finished','complete','completed'))
def prior():
    return read(PREVIOUS)['state']
def record(phase,**k):
    row=dict(phase=phase,local=scan.tm(),pid=os.getpid(),**k)
    print(row,flush=True);save(A/'tail.json',row)
def current():
    return (PAUSE.stat().st_ino,PAUSE.stat().st_mtime_ns) if PAUSE.exists()else None
def eligible():
    state=read(Q)['stage'];done=read(A/'foreground.json')['name']
    receipts=[]
    for mode in ('joint','single'):
        for sub in ('scores','follow'):
            f=W/mode/sub/'done.json'
            x=read(f) if f.is_file()else {}
            receipts.append(x.get('rollouts',0)if sub=='scores'else len(x.get('checkpoints',[])))
    return permitted(state,done,receipts,prior(),any(A.glob('hold.*')))
def reserve():
    # Before launching any new foreground job. The workers finish their current episodes.
    with (A/'transition.lock').open('a+')as tx:
        fcntl.flock(tx,fcntl.LOCK_EX)
        PAUSE.touch()
    with (D/'serial.lock').open('a+')as done:
        fcntl.flock(done,fcntl.LOCK_EX)
    return scan.resources()
def handoff():
    with (A/'tail.lock').open('a+')as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        token=current()
        record('last_in_queue',hold=list(token)if token else None)
        with (A/'foreground.lock').open('a+')as queue, (A/'transition.lock').open('a+')as tx:
            fcntl.flock(queue,fcntl.LOCK_EX)
            fcntl.flock(tx,fcntl.LOCK_EX)
            if token is None or current()!=token or not eligible():
                record('held',leader=read(Q)['stage']);return
            with (Q.parent/'owner.lock').open('a+')as owner:
                try:fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:record('reserved');return
                if not eligible()or any(v[1]>512 for v in scan.resources()['gpu']):
                    record('busy');return
                previous=prior()
                PAUSE.rename(A/('scan-hold-receipt-'+str(time.time_ns())))
                record('backfill',resume=True)
        original=scan.stopped
        def stopped():
            if original():return True
            if read(Q)['stage']!='gar182_research_done' or prior()!=previous or any(A.glob('hold.*')):
                PAUSE.touch();return True
            with (Q.parent/'owner.lock').open('a+')as f:
                try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    PAUSE.touch();return True
            return original()
        scan.stopped=stopped
        try:scan.main()
        finally:
            scan.stopped=original
            record('released',last=read(D/'current.json')['phase'])
def check():
    a=['gar182_research_done','research_done',[5760,3,1152,3],'queued_blocked_native_vulkan_and_assets',False]
    assert permitted(*a)
    def change(i,value):
        b=list(a);b[i]=value;return permitted(*b)
    assert not change(0,'gar182_train')and not change(1,'error')
    assert not change(3,'train')and not change(4,True)
    for i in range(4):
        u=a[2].copy();u[i]-=1
        assert not change(2,u)
    print('tail conditions pass',eligible(),read(Q)['stage'])
if __name__=='__main__':
    if sys.argv[1]=='reserve':print(reserve())
    elif sys.argv[1]=='join':handoff()
    elif sys.argv[1]=='check':check()
    else:raise ValueError('check, join, or reserve')
