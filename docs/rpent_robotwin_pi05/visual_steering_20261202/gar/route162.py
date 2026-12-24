"""Install the existing 159 job at the B completion boundary, without waking any GPU or touching B training."""
from pathlib import Path
import time,sys,os,hashlib
from switch155 import G,M,read,write
from resume162 import E,H,verify,sha,Q,job,D
ORIGIN='e681a3f72b5443fe761f6daecb237174a9b73702a15ad9429a341e8ca44f5339'
CALL="""
    def missed162(phase):
        if not (sys.argv[1]=='select' and '--output' in sys.argv and
            Path(sys.argv[sys.argv.index('--output')+1]).resolve()==HERE.parent/'one-selection149b'):
            return
        import subprocess,traceback
        try:
            base=HERE.parent
            with (base/'handoff162'/('owner-'+phase+'.log')).open('ab')as f:
                p=subprocess.run([sys.executable,'-Bu',base/'review146/resume162.py',phase],
                           stdout=f,stderr=subprocess.STDOUT)
            print('GAR162',phase,p.returncode,flush=True)
        except Exception:traceback.print_exc()
    missed162('before')
    main()
    missed162('after')
"""
def main(apply):
    assert __debug__ and E.resolve()==E and E.stat().st_uid==os.getuid()
    q=verify('gar152_train_b')
    assert sha(E)==ORIGIN and not (H/'queued.json').exists()
    assert not job.J.exists() and not (job.W/'finished.json').exists()
    assert read(M/'panel150.json')['stage']=='queued'
    assert read(D/'handoff.json')['phase']=='preflight_failed_return_to_eval154'
    assert not any((G/('one-selection'+key)).exists() for key in ('149b','150fixed','150expert'))
    assert not (D/'pause').exists() and read(M/'preflight162.json')['versioned_files']==98
    original=E.read_text()
    key="if __name__=='__main__':\n    main()\n"
    assert original.count(key)==1
    text=original.replace(key,key.split(':')[0]+':\n'+CALL)
    compile(text,str(E),'exec')
    assert text.replace(CALL,"    main()\n")==original
    # Exercise routing with a local fake process. No training or evaluation is run here.
    from unittest.mock import patch
    import types,tempfile
    with tempfile.TemporaryDirectory(dir=M) as d:
        here=Path(d)/'eval149';here.mkdir();(here.parent/'handoff162').mkdir()
        for name,action,want in [('149b','select',['before','matrix','after']),('149b','plan',['matrix']),('149a','select',['matrix'])]:
            rec=[]
            def logged(cmd,**kw):
                rec.append(cmd[-1])
                return types.SimpleNamespace(returncode=0)
            with patch.object(sys,'argv',['eval142',action,'--output',str(here.parent/('one-selection'+name))]),patch('subprocess.run',logged):
                exec('if True:\n'+CALL,dict(Path=Path,HERE=here,main=lambda:rec.append('matrix'),sys=sys))
            assert rec==want,rec
    ticket=dict(owner=q['pid'],before=ORIGIN,active=hashlib.sha256(text.encode()).hexdigest(),time=time.time(),
      entry=sha(M/'resume162.py'),camera=sha(M/'recap162.py'),cards=[5,6],batch=32,layers=12,
      order=['B_50000','missing_RGB','probe_12','GAR159_100000','eval159_19_follow93','B_eval19','supplement_4_3'])
    print('verified',ticket['order'],flush=True)
    if not apply:return
    assert read(Q)==q and sha(E)==ORIGIN
    H.mkdir(exist_ok=True,mode=0o700)
    assert H.resolve()==H and H.stat().st_uid==os.getuid()
    write(H/'eval142.before',original)
    assert sha(H/'eval142.before')==ORIGIN
    write(H/'queued.json',ticket)
    write(E,text)
    assert read(Q)==q and sha(E)==ticket['active'] and read(H/'queued.json')==ticket
    print('registered',ticket['active'],flush=True)
if __name__=='__main__':main(sys.argv[1]=='start')
