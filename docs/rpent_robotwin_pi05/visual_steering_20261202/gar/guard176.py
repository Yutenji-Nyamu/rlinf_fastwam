"""Retry the existing GAR 174 trainer from committed states. Never take over an evaluator or a different owner."""
import fcntl,os,sys,time,json,shutil,subprocess,traceback
from pathlib import Path
from build174 import W,M,J,T,read,write
from handoff158 import Q,idle
from rescue166 import verified
from maps174 import available
O=M/'round176'
STATE=W/'guard176.json'
def live(pid,script):
    try:
        path=Path('/proc')/str(pid)
        return path.stat().st_uid==os.getuid() and os.fsencode(M/script) in (path/'cmdline').read_bytes().split(b'\0')
    except OSError:return False
def report(action,**fields):
    data=dict(time=time.time(),pid=os.getpid(),action=action,**fields)
    write(STATE,data)
    print(time.ctime(),action,fields,flush=True)
def released(lock):
    with lock.open('a+') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return False
    return True
def training(rec,history):
    if rec.get('cards')!=[5,6] or rec.get('window')!=100 or rec.get('task')!='put_object_cabinet':return False
    stage=rec['stage']
    if stage=='gar174_error':
        stage=next((r['stage'] for r in reversed(history) if r['pid']==rec['pid'] and r['stage']!='gar174_error'),'')
    return stage in ('gar174_train','gar174_fill','gar174_verify_batch','gar174_resume','gar174_preflight')
def checkpoint():
    k=verified(J)
    ck=J/'checkpoints'/f'global_step_{k}'
    files=[ck/'size_policy.json',ck/'actor/model_state_dict/full_weights.pt',*(ck/'actor/local_shard_checkpoint'/f'checkpoint_rank_{i}.pt' for i in (0,1))]
    assert sum(p.stat().st_size for p in files)==read(ck/'size_complete.json')['bytes']
    return k
def needs(k):
    part=int(k>=33500)+int(k>=66500)
    return read(W/f'active/32-{part}/map.json')['gib']+96
def wait_time(k,last,n):
    strikes=n+1 if k==last else 1
    return strikes,min(1800,30*2**min(strikes-1,6))
def launch(name):
    with (O/(name+'.retry.log')).open('a') as f:
        return subprocess.Popen([sys.executable,'-Bu',M/(name+'.py')],env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),
            cwd=M,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
def restore_extra():
    extra=read(W/'next175.json')
    if (extra['stage'] in ('gar175_waiting','gar175_blocked') and not live(extra['pid'],'after175.py')
        and released(W/'owner175.lock') and read(Q)['stage'].startswith('gar174_') and read(Q)['stage']!='gar174_error'):
        return launch('after175')
def poll():
    return [json.loads(s) for s in (W/'history.jsonl').read_text().splitlines() if s.endswith('}')]
def watch():
    parent=read(Q)
    if not training(parent,poll()):return
    report('watching',owner=parent['pid'],step=checkpoint())
    last=-1;n=0;attempts=0;started=None
    while True:
        rec=read(Q)
        if not training(rec,poll()):
            report('handoff',stage=rec['stage'],attempts=attempts);return
        if (O/'stop176').exists():
            report('manual_stop');return
        if live(rec['pid'],'run174.py') or not released(Q.parent/'owner.lock'):
            if rec['stage']!='gar174_error':
                restore_extra()
                if started is not None:
                    latest=read(J/'retention118.json')['latest']
                    if latest>last:
                        report('resumed',owner=rec['pid'],start=last,step=checkpoint(),attempts=attempts)
                        started=None
            time.sleep(20);continue
        if started is not None and started.poll() is None:
            time.sleep(15);continue
        if read(J/'retention118.json')['latest']==100000:
            report('check_final',stage=rec['stage']);return
        k=checkpoint()
        n,delay=wait_time(k,last,n)
        last=k
        report('backoff',start=k,delay=delay,consecutive=n,attempts=attempts)
        time.sleep(delay)
        while read(Q)==rec and not (O/'stop176').exists():
            if available()>=needs(k) and shutil.disk_usage(J).free>60*2**30:
                try:idle();break
                except RuntimeError:pass
            report('resources',start=k,ram_gib=round(available(),1),needed=round(needs(k),1),free_gib=round(shutil.disk_usage(J).free/2**30,1))
            time.sleep(45)
        if read(Q)!=rec or (O/'stop176').exists() or not released(Q.parent/'owner.lock'):continue
        if live(rec['pid'],'run174.py') or checkpoint()!=k:continue
        started=launch('run174')
        attempts+=1
        report('launched',owner=started.pid,start=k,attempts=attempts)
        time.sleep(15)
def main():
    with (W/'guard176.lock').open('a+')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:watch();return
            except Exception:
                report('audit_retry',reason=traceback.format_exc()[-380:]);time.sleep(90)
                if not training(read(Q),poll()):return
if __name__=='__main__':main()
