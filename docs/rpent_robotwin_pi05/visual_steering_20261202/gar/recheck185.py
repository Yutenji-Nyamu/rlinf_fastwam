"""Bounded work at X's next saved boundary. Reuse the completed frozen feature lease."""
from pathlib import Path

import time,sys,os,fcntl,traceback,hashlib,json
import switch185 as s
A=s.A;Y=s.Y;H=s.H
def retain():
    fg=s.read(A/'foreground.json')
    assert fg['name']=='x185_train' and s.read(s.Q)['pid']==fg['pid']
    pid=int((Y/'train.pid').read_text())
    directory=Path('/proc',str(pid))
    assert directory.stat().st_uid==os.getuid() and int((directory/'stat').read_text().split(') ',1)[1].split()[1])==fg['pid']
    assert str(s.X/'retained.py').encode() in (directory/'cmdline').read_bytes().split(b'\0')
    [fd]=[k for k in (Path('/proc',str(fg['pid']))/'fd').iterdir()if os.readlink(k)=='/memfd:x185-prefix (deleted)']
    lease=os.open(fd,os.O_RDONLY)
    assert os.fstat(lease).st_size==718172*409600
    assert 1000<=s.read(Y/'run/latest.json')['step']<119500 and not (H/'pi185/ready.json').exists()
    return lease,fg['pid']

def main():
    s.verify();s.receipts()
    production=sys.argv[1:]==['labels']
    pilot=sys.argv[1:]==['joint']
    assert production or pilot or len(sys.argv)==1
    lockfile='jointprobe185.lock' if pilot else 'labels185.lock' if production else 'recheck185.lock'
    with (A/lockfile).open('a+')as serial:
        fcntl.flock(serial,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if pilot:
            source=s.read(A/'foreground.json')
            assert source['name']=='labels185'
            while True:
                fg=s.read(A/'foreground.json')
                if fg['pid']!=source['pid'] or any(A.glob('hold.*')) or (A/'pause').exists():return
                if fg['name']=='x185_train':
                    if not (H/'pi185/labels185.json').exists():return
                    if s.read(Y/'run/latest.json')['step']>source['at']:break
                elif fg['name'] not in ('labels185','x185_preflight','x185_probe','handoff185'):return
                time.sleep(8)
            assert s.read(H/'pi185/labels185.json')['keys']==617684
            assert not (H/'pi185/joint-probe.json').exists()
            assert not (Y/'request-yield').exists()
            s.verify()
        fd,old=retain()
        marker=Y/'request-yield'
        token='primary185-'+str(os.getpid())
        with marker.open('x')as f:f.write(token)
        print('holding',old,fd,token,flush=True)
        while Path('/proc',str(old)).exists():
            if s.read(A/'foreground.json')['pid']!=old:raise RuntimeError('owner changed')
            time.sleep(4)
        with (A/'foreground.lock').open('a+')as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            prev=s.read(A/'foreground.json')
            assert prev['pid']==s.read(s.Q)['pid']==old and prev['name']=='x185_yielded'
            step=s.read(Y/'run/latest.json')['step']
            assert step==prev['step']==s.read(Y/'run/yielded.json')['step'] and step%500==0
            assert marker.read_text()==token and not any(A.glob('hold.*'))
            s.verify();s.idle()
            os.environ.update(X185_PREFIX=f'/proc/{os.getpid()}/fd/{fd}',X185_KEEPER=str(os.getpid()),X185_INODE=str(os.fstat(fd).st_ino))
            (A/'run182.pid').write_text(str(os.getpid()))
            s.save(A/'foreground.json',dict(name='handoff185',pid=os.getpid(),time=time.time()))
            marker.unlink()
            try:
                tasks=[('precision185',s.M/'pi185/precision185.py',[],{}),
                       ('review185_replay',s.M/'agent_round185.py',[],{'REVIEW185_HANDOFF':str(step)})]
                if production:
                    tasks=[tasks[1],('labels185',s.M/'pi185/produce185.py',[],{})]
                if pilot:tasks=[('joint185_probe',s.M/'pi185/probe_joint185.py',[],{})]
                for name,prog,args,env in tasks:
                    s.stage(name,at=step)
                    with s.exclusive():
                        rc,msg=s.invoke(name,prog,args,env)
                    s.idle()
                    report=dict(time=time.time(),stage=name,status=rc,checkpoint=step)
                    with (Y/'handoff.jsonl').open('a')as f:print(json.dumps(report),file=f)
                    print(report,msg[-500:],flush=True)
                # Main training takes the next lease as soon as its data/config are fully prepared.
                if (H/'pi185/ready.json').exists():
                    s.stage('pi185_priority',at=step)
                    return
                native=s.invoke
                def invoke(name,program,args,env=None):
                    if name=='train' and os.environ.get('X185_PREFIX'):
                        try:return native(name,s.X/'retained.py',[],env)
                        finally:
                            os.environ.pop('X185_PREFIX',None)
                            os.close(fd)
                    return native(name,program,args,env)
                s.invoke=invoke
                s.replace()
            except Exception:
                s.stage('error',message=traceback.format_exc()[-1000:])
                raise
if __name__=='__main__':main()
