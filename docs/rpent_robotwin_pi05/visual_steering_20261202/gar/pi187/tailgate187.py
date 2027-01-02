"""Retain the 50-task native 181 scan behind the live pi187 owner. Nothing runs alongside training."""
from pathlib import Path
import fcntl,os,time,sys,json
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'five182'))
import runner187
import tail182 as native
from tail182 import A,read,save,current,PAUSE,scan,prior,Q,record,D
H=R.parents[1]/'handoff182'
T=H/'pi187'
U=H/'astra187/v2/serial187'
DISPATCH=T/'continuation200/dispatch.json'
ENTRY='gar182_pi187_complete'
FRONT=read(DISPATCH)['pid']
STATE=R/'native-tail-state.json'
def info(phase,**kwargs):
    v=dict(phase=phase,time=time.time(),pid=os.getpid(),**kwargs)
    save(STATE,v);print(v,flush=True)
def ready(q,f):
    return (q.get('stage')==ENTRY and q.get('completed') and f.get('name')=='pi187_complete'
        and f.get('completed') and q.get('pid')==f.get('pid')==FRONT and q.get('cards')==[5,6]
        and q.get('order',[])[-1:]==['multi181 fallback only'] and not any(A.glob('hold.*')) and not (A/'pause').exists())
def finished():
    if not ready(read(Q),read(A/'foreground.json')):return False
    state=read(DISPATCH)
    if state.get('state')!='complete' or state.get('pid')!=FRONT:return False
    selection=read(T/'final/done48.json')
    if selection['rollouts']!=1680 or state['winner']!=selection['selected']:return False
    if not (T/'pure188/done.json').is_file() or read(T/'pure188/done.json')['cases']!=240:return False
    for run,step in [(187,selection['selected']),(182,180000)]:
        folder=U/f'ten-gar{run}-five-{step}'
        done=read(folder/'done.json')
        if not (done['cohort']==240 and done['protocol']=='budget12' and done['sha256']==read(folder/'model187.json')['sha256']):return False
    return True
def eligible():
    return finished() and prior() in ('queued_blocked_native_vulkan_and_assets','finished','complete','completed')
# Same physical card, priority and pause checks as tail182, with the current front-end completion stage.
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
            if read(Q)['stage']!=ENTRY or prior()!=previous or any(A.glob('hold.*')):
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

def preflight():
    order=read(D/'order.json')
    assert len(order)==len(set(order))==50
    assert len([s for s in order if (D/'tasks'/s).is_dir()])==50
    rows=[read(D/'tasks'/s/'summary.json')for s in order if (D/'tasks'/s/'summary.json').exists()]
    assert all(r['count']==192 for r in rows)
    assert scan.D==D and native.PAUSE.is_file() and current()
    assert not ready(read(Q),read(A/'foreground.json'))
    f=dict(pid=FRONT,name='pi187_complete',completed=True)
    q=dict(f,cards=[5,6],order=['multi181 fallback only'],stage=ENTRY)
    assert ready(q,f) and not ready(dict(q,stage='gar182_pi187_train'),f)
    assert not ready(q,dict(f,completed=False))
    assert not ready(dict(q,pid=-1),f)
    return dict(tasks=len(order),complete=len(rows),to_run=192*(50-len(rows)),next_task=order[len(rows)],prior=prior())
def watch():
    p=Path('/proc')/str(FRONT)
    identity=p.stat().st_ino
    assert p.stat().st_uid==os.getuid() and read(DISPATCH)['endpoint']==200000
    assert os.fsencode(R/'front192.py') in (p/'cmdline').read_bytes().split(b'\0')
    assert read(Q)['pid']==FRONT and read(Q)['order'][-1:] == ['multi181 fallback only']
    token=current()
    info('waiting_for_pi',controller=FRONT,**preflight())
    while True:
        try:
            if p.stat().st_ino!=identity or (p/'stat').read_text().rsplit(')',1)[1].split()[0]=='Z':break
        except FileNotFoundError:break
        time.sleep(12)
    if token!=current() or not eligible():info('held_by_priority_or_incomplete');return
    info('checking_locks')
    handoff()
    info('ended',last=read(A/'tail.json')['phase'])
if __name__=='__main__':
    if sys.argv[1:]==['check']:print(preflight())
    else:
        assert sys.argv[1:]==['arm'] and __debug__
        with (R/'native-tail.lock').open('a+') as fd:
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            watch()
