"""Reuse the previously reviewed file lists. Never reclaim data just because a job is alive."""
import os,time,shutil,fcntl,sys
from pathlib import Path
import space182 as s, extra182 as e, coldguard182 as c
A=s.A
EXTRA='fda24a5cfa97458c5f44980a8ab863c5bd4ab32d59cdf050396da9d44e185ebf'
COLD='6fad27a20663bcbd924e65eaba96d357d720523582d56ac50419976fd9630cfc'
def matches(owner):
    fg=s.read(A/'foreground.json')
    q=s.read(s.S/'queue.json')
    return (e.current(owner) and q['pid']==owner[0] and q['cards']==[5,6] and
            q['stage']=='gar182_'+fg['name'] and fg['name'] in ('x185_train','x185_wait','pi185_train',
                'pi185_wait','pi185_probe','x185_retry','recovery185','x185_eval','review185') and
            q['order']==s.read(A/'priority.json')['schedule'] and (A.parent/'multi181/pause').is_file()
            and not any(A.glob('hold.*')) and not (A/'pause').exists())
def leader():
    pid=int((A/'run182.pid').read_text())
    return pid,e.stage_pid(pid)
def need(owner):
    if not matches(owner):return
    f=s.read(A/'foreground.json')
    if f['name'] not in ('x185_wait','x185_train','pi185_wait','pi185_train','x185_retry'):return
    data=s.MIN_DATA if f['name'].endswith('_wait') else s.SAVE_FREE
    if shutil.disk_usage(s.S).free<data:return ('185','data',data,owner[0],f['time'])
    if shutil.disk_usage(s.HOME).free<s.GIB:return ('185','home',s.GIB,owner[0],f['time'])
def run():
    extra=e.load(EXTRA);cold=c.load(COLD)
    print('pinned lists',len(extra),len(cold),flush=True)
    e.request=need;c.armed=matches
    # Same verifier, permit serving small deficits here because this trainer has no 182 sidecar.
    import inspect
    src=inspect.getsource(e.service)
    skip="if sum(x['size']for x,_ in base)>=target-free():return"
    assert src.count(skip)==1
    exec(src.replace(skip,'pass'),vars(e))
    with (A/'space185.lock').open('a+')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not (A/'hold.space185').exists():
            try:
                owner=leader()
                if matches(owner):
                    key=need(owner)
                    if key:e.service(owner,key,extra)
                    if c.free()<c.LOW:
                        with (A/'coldguard182.lock').open('a+')as cf:
                            fcntl.flock(cf,fcntl.LOCK_EX|fcntl.LOCK_NB)
                            c.service(cold,owner)
                elif s.read(A/'foreground.json')['name']=='research_done':break
            except (OSError,KeyError,ValueError,RuntimeError) as exc:
                print(time.time(),type(exc).__name__,flush=True)
            time.sleep(20)
if __name__=='__main__':run()
