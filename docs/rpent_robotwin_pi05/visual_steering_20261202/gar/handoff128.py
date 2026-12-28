"""Transition at the end of label production. Take the existing foreground lock and cache."""
from pathlib import Path
import os,fcntl,time,traceback,json
import switch128 as s
A,H=s.A,s.H
P=H/'pi185'
def claim():
    s.verify();s.receipts()
    fg=s.read(A/'foreground.json')
    prev=fg['pid']
    src=Path('/proc',str(prev))
    assert src.stat().st_uid==os.getuid() and fg['name']=='labels185'
    assert s.read(s.Q)['pid']==prev and s.read(s.Q)['cards']==[5,6]
    assert int((A/'run182.pid').read_text())==prev
    assert not any(A.glob('hold.*')) and not (A/'pause').exists()
    assert fg['at']==s.read(H/'x185/run/latest.json')['step']==3000
    assert s.read(s.Y/'prepared.json')['batch']==128
    [path]=[k for k in (src/'fd').iterdir()if os.readlink(k)=='/memfd:x185-prefix (deleted)']
    fd=os.open(path,os.O_RDONLY)
    assert os.fstat(fd).st_size==718172*409600
    req=dict(stage='joint185_probe',after='x185b128',previous=prev,pid=os.getpid())
    marker=P/'ready.json'
    with marker.open('x')as f:json.dump(req,f)
    print('waiting for labels, holding the validated prefix',req,flush=True)
    while src.exists():
        assert s.read(A/'foreground.json')['pid']==prev
        time.sleep(3)
    return marker,req,fd

def main():
    marker,req,fd=claim()
    with (A/'foreground.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prev=s.read(A/'foreground.json')
        assert prev['pid']==s.read(s.Q)['pid']==req['previous'] and prev['name']=='pi185_priority'
        assert s.read(marker)==req and not any(A.glob('hold.*')) and not (A/'pause').exists()
        s.verify();s.idle()
        os.environ.update(X185_PREFIX=f'/proc/{os.getpid()}/fd/{fd}',X185_KEEPER=str(os.getpid()),X185_INODE=str(os.fstat(fd).st_ino))
        info=s.read(A/'priority.json')
        info.update(schedule=['pi185 joint probe then primary training when ready',
                              'x185b128 60k and eval, yield on saved boundary',
                              'remaining eligible queue','multi181 fallback only'])
        s.save(A/'priority.json',info)
        marker.rename(P/f"accepted-probe-{req['pid']}.json")
        (A/'run182.pid').write_text(str(os.getpid()))
        s.save(A/'foreground.json',dict(name='handoff185',pid=os.getpid(),time=time.time()))
        try:
            if (P/'labels185.json').is_file() and s.read(P/'labels185.json')['keys']==617684:
                s.stage('joint185_probe',at=3000)
                with s.exclusive():
                    rc,msg=s.invoke('joint185_probe',s.M/'pi185/probe_joint185.py',[],{})
                s.idle()
                print('primary joint probe',rc,msg[-700:],flush=True)
                s.save(P/'joint-attempt.json',dict(time=time.time(),status=rc,owner=os.getpid()))
            else:
                print('label receipt incomplete; leaving joint probe pending',flush=True)
            if marker.exists():
                s.stage('pi185_priority')
                return
            s.replace()
        except Exception:
            s.stage('error',message=traceback.format_exc()[-1000:])
            raise

if __name__=='__main__':main()
