"""One-time bridge for the initial finite-wait camera ingest workers.

Only a worker that exited with its explicit pre-capture timeout may be
restarted. A confirmed orderly stop, a validation error or missing ownership
is never a restart signal. New workers wait on the manifests, with one
nonblocking, exclusive process lock per GPU and one for CPU assembly.
"""
from poolplus186 import *
import fcntl
import subprocess

def alive(pid,program):
    path=Path('/proc')/str(pid)
    try:
        argv=(path/'cmdline').read_bytes().split(b'\0')
        return (path.stat().st_uid==os.getuid() and (path/'cwd').samefile(BASE)
                and program.encode() in argv[1:])
    except FileNotFoundError:
        return False


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    frozen=sha(DATA/'frozen.json')
    pending={'plus-teacher-'+str(card):card for card in [5,6]}
    pending['plus_complete']=None
    with (BASE/'plus_lifetime.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        originals={name:int((BASE/(name+'.pid')).read_text()) for name in pending}
        print('waiting for completion or legacy deadline',originals,flush=True)
        while pending:
            dest=dirs('full')[0]/'x186'
            if (dest/'check_poolplus.json').is_file() or (dest/'run/latest.json').is_file():
                print('completed',time.time(),flush=True)
                return
            for name,card in list(pending.items()):
                pid=originals[name]
                program='poolplus_stream.py' if card else 'poolplus_finish.py'
                if alive(pid,program):continue
                f=BASE/(name+'.pid')
                log=BASE/(name+'.log')
                reason=log.read_text()[-1024:]
                timed_out=any('TimeoutError: '+s in reason for s in (
                    'no new complete frames','full admission not available yet','waiting for camera admission','missing teacher shards'))
                if int(f.read_text())==pid and timed_out and sha(DATA/'frozen.json')==frozen:
                    assert not (dest/'check_poolplus.json').exists()
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(card) if card else '')
                    args=[sys.executable,'-Bu',program]+(['worker'] if card else [])
                    with log.open('ab') as out:
                        child=subprocess.Popen(args,env=env,stdout=out,stderr=out,stdin=subprocess.DEVNULL,start_new_session=True,cwd=BASE)
                    f.write_text(str(child.pid))
                    print(name,pid,'deadline removed',child.pid,time.time(),flush=True)
                else:
                    print(name,pid,'no restart',time.time(),flush=True)
                del pending[name]
            time.sleep(4.)


if __name__=='__main__':
    main()
