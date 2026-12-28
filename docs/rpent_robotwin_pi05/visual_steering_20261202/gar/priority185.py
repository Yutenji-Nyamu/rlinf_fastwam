"""Re-enter the existing foreground lease after an error or a verified checkpoint handoff."""
import os,sys,fcntl,time,traceback
import switch185 as s
from pathlib import Path

def main():
    with (s.A/'foreground.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        old=s.read(s.A/'foreground.json')
        assert old['name'] in ('error','x185_yielded','recovery185_done','pi185_probe_done','pi185_priority')
        assert old['pid']==int((s.A/'run182.pid').read_text()) and not Path('/proc',str(old['pid'])).exists()
        assert s.read(s.Q)['stage'].startswith('gar182_') and s.read(s.Q)['cards']==[5,6]
        assert (s.M/'multi181/pause').is_file() and not any(s.A.glob('hold.*'))
        s.receipts();s.verify();s.idle()
        task=sys.argv[1]
        assert task in ('x','record','pilot')
        if task=='x':
            assert not (s.Y/'request-yield').exists()
        (s.A/'run182.pid').write_text(str(os.getpid()))
        s.save(s.A/'foreground.json',dict(name='handoff185',pid=os.getpid(),time=time.time()))
        try:
            if task=='record':
                s.stage('recovery185')
                rc,msg=s.invoke('record',s.M/'recovery185/capture.py',[])
                if rc or not (s.H/'recovery185/done.json').is_file():raise RuntimeError(msg[-700:])
                s.stage('recovery185_done')
            elif task=='pilot':
                s.stage('pi185_probe')
                with s.exclusive():rc,msg=s.invoke('pi185-probe',s.M/'pi185/pilot.py',[])
                if rc:raise RuntimeError(msg[-700:])
                s.stage('pi185_probe_done')
            else:s.replace()
        except Exception:
            s.stage('error',message=traceback.format_exc()[-1000:])
            raise

if __name__=='__main__':main()
