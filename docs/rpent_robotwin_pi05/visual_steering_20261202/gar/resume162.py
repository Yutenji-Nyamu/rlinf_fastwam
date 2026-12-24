"""One-shot rerun of the missed GAR159 and supplement150 entries, inside the B handoff."""
from pathlib import Path
import time,os,sys,shutil,subprocess,traceback,json
if __name__=='__main__' and sys.argv[1]=='evaluate':
    import eval159
    eval159.run(Path(sys.argv[2]),list(map(Path,sys.argv[3:])),True)
    sys.exit(0)
import arm159,serve159 as job,recap162
from switch155 import M,G,B,write,read
from run152 import PY,ENV,JOBS
from handoff158 import Q,chain,idle,sha,D
H=G/'handoff162'
E=G/'eval149/eval142.py'
HOME=Path.home()/'gar162-eval'
def verify(stage):
    q=read(Q)
    assert q['stage']==stage and q['cards']==[5,6]
    assert chain(q['pid'],[M/'gate157.py'])==[tuple(k)for k in read(M/'preflight162.json')['owner']]
    assert read(G/'one-selection149a/overall.json')['episodes']==3648
    assert read(JOBS/'gar154-one/retention118.json')['latest']==80000
    assert sha(G/'handoff160/decision.json')==read(G/'handoff160/attached.json')['source']
    assert arm159.payload()==read(M/'queue159.json')['source']
    assert job.choose(read(G/'handoff160/decision.json')['trials'])==[(32,12)]
    assert not HOME.is_symlink() and HOME.resolve()==HOME
    return q
def handoff(phase):
    q=verify('gar152_eval_b')
    assert read(JOBS/'gar149b-one/retention118.json')['latest']==50000
    assert read(max((JOBS/'gar149b-one').glob('launches/*'))/'outcome.json')['cleanup_completed']
    assert os.getppid()>1 and chain(os.getppid(),[E,M/'gate157.py'])[-1][0]==q['pid']
    ticket=read(H/'queued.json')
    assert sha(E)==ticket['active'] and sha(Path(__file__))==ticket['entry'] and sha(M/'recap162.py')==ticket['camera']
    assert ticket['owner']==q['pid']
    # Never occupy the cards outside a live B boundary. The evaluator waits on us.
    idle()
    return q
def first():
    assert not job.J.exists() and not (job.W/'finished.json').exists()
    job.mark('capture_resume',pending=len(recap162.todo(read(D/'manifest159.json'))),lanes=8)
    begin=time.time()
    recap162.collect()
    proof=read(G/'handoff160/decision.json')
    write(M/'short158.json',dict(trials=proof['trials'],formal=False,source='real_78500',
        selection=proof['choice'],capture_s=time.time()-begin,capture=read(D/'capture.json')))
    job.prepare()
    assert read(M/'receipts159.json')['count']==20
    job.train(32,12)
    models=job.paths()
    job.mark('evaluate',steps=[int(p.name[12:])for p in models],groups=19,episodes=3648,follow=93,lanes=24)
    cpu=job.background('reply159.py',['score',*models])
    out=job.O
    if shutil.disk_usage(G).free < 45*2**30:
        out=HOME/'style-selection159'
        assert shutil.disk_usage(Path.home()).free>25*2**30
        HOME.mkdir(exist_ok=True,mode=0o700)
    write(H/'evaluation-root.json',dict(path=str(out)))
    assert not out.exists()
    subprocess.run([PY,'-Bu',M/'resume162.py','evaluate',out,*models],cwd=B,env=dict(ENV,CUDA_VISIBLE_DEVICES='5,6'),check=True)
    assert read(out/'overall.json')['episodes']==3648
    write(job.W/'finished.json',dict(time=time.time(),episodes=3648,follow_cpu_exit=cpu.poll(),
                      selection=read(job.J/'retention118.json')['evaluation'],output=str(out)))
def supplement(q):
    assert read(G/'one-selection149b/overall.json')['episodes']==3648
    assert read(M/'panel150.json')['stage']=='queued'
    results={}
    for name,k in [('fixed',4),('expert',3)]:
        idle()
        out=G/('one-selection150'+name)
        if not (out/'overall.json').exists():
            write(Q,dict(q,pid=os.getpid(),stage='gar150_'+name,groups=k,episodes=k*192,
                         candidates=[48000 if name=='fixed' else 50000],time=time.time()))
            rc=subprocess.run([PY,'-Bu',M/'panel150.py','start',name],cwd=B,env=ENV).returncode
            if rc:
                results[name]=dict(returncode=rc)
                continue
        report=read(out/'overall.json')
        assert report['episodes']==k*192
        results[name]=dict(returncode=0,success=[r['success']for r in report['rows']])
    ok=all('success'in r for r in results.values())
    write(M/'panel150.json',dict(stage='done'if ok else 'check',updated=time.time(),done=results))
    assert ok
def run(phase):
    assert phase in ('before','after')
    if (H/(phase+'-started.json')).exists():return
    q=handoff(phase)
    if phase=='before':assert not (G/'one-selection149b/overall.json').exists()
    write(H/(phase+'-started.json'),dict(time=time.time(),queue=q))
    try:
        if phase=='before':first()
        else:supplement(q)
        write(H/(phase+'-done.json'),dict(time=time.time()))
    except BaseException:
        write(H/(phase+'-error.json'),dict(time=time.time(),step=job.endstep(),message=traceback.format_exc()[-1550:]))
        raise
    finally:
        if read(Q).get('pid')==os.getpid():write(Q,dict(q,time=time.time()))
        if phase=='after' and sha(E)==read(H/'queued.json')['active']:
            old=H/'eval142.before'
            assert sha(old)==read(H/'queued.json')['before']
            write(E,old.read_text())
        idle()
if __name__=='__main__':
    run(sys.argv[1])
