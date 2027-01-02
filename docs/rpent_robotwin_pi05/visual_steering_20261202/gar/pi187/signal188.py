"""Once per later segment, CPU only. Uses existing complete checkpoints and the live read-only cache."""
import fcntl,os,time,sys,subprocess,json
from pathlib import Path
from midwatch187 import R,P,T,F,D,CK,read,owner,PID
def ready(fg,ck,pid=PID):
    return fg.get('pid')==pid and fg['name']=='pi187_train' and fg.get('phase')=='run' and (
        fg['at']+1000<=ck<=fg['to']-1500 and ck>=55000)
def run(extended=False):
    import deck187 as d
    target,deck,env_for,pid,live=T,D,d.env,PID,owner
    if extended:
        import deck190
        target,deck,env_for=deck190.E,deck190.X,deck190.environment
        pid=read(F/'foreground.json')['pid']
        proc=Path('/proc')/str(pid)
        identity=proc.stat().st_ino
        assert proc.stat().st_uid==os.getuid() and os.fsencode(R/'front192.py') in (proc/'cmdline').read_bytes().split(b'\0')
        def live():
            try:
                return (proc.stat().st_ino==identity and read(F/'foreground.json')['pid']==pid
                        and (proc/'stat').read_text().rsplit(')',1)[1].split()[0]!='Z')
            except FileNotFoundError:return False
    from production185 import PY,B
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    with (R/'signal188.lock').open('a+')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        edges=read(target/'joint185/draws64.json')['edges']
        done=set()
        while live():
            fg=read(F/'foreground.json')
            ck=read(CK/'retention118.json')['latest']
            if ck>=edges[-1]:break
            if ready(fg,ck,pid) and fg['part']not in done:
                part=fg['part']
                slot=read(deck/'active159.json')['map']
                lease=read(Path(slot).parent/'lease.json')
                out=R/f'diag{ck}.log'
                if not lease['active'] or not (lease['lo']==edges[part] and lease['hi']==edges[part+1]):
                    time.sleep(20)
                    continue
                if not out.exists() and (CK/'checkpoints'/f'global_step_{ck}'/'size_complete.json').is_file():
                    env=dict(env_for(''),GAR_PROBE_STEP=str(ck),MKL_NUM_THREADS='4',OMP_NUM_THREADS='4')
                    with out.open('xb')as log:
                        task=subprocess.run(['nice','-n','12',PY,'-Bu',R/'grad187.py',deck,CK,T,R.parent/'pi185'],cwd=B,env=env,
                            stdout=log,stderr=log,stdin=subprocess.DEVNULL)
                    print(part,ck,'exit',task.returncode,flush=True)
                if out.exists() and out.read_bytes().count(b'RESULT ')==3:done.add(part)
            time.sleep(30)
if __name__=='__main__':
    assert not ready(dict(pid=PID,name='pi187_train',phase='fill',at=54000,to=58500),55000)
    assert ready(dict(pid=PID,name='pi187_train',phase='run',at=54000,to=58500),55000)
    if sys.argv[1:]==['arm']:run()
    elif sys.argv[1:]==['continue']:run(True)
