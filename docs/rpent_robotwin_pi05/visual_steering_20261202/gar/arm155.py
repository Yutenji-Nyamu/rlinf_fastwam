"""Pass control at an evaluation boundary, keeping the original owner's training order."""
from pathlib import Path
import hashlib,time,os,subprocess,sys,signal,json
M=Path(__file__).resolve().parent
G=M.parent
sys.path.insert(0,str(G.parents[2]/'ops'))
from switch155 import W,S,NOW,write,read,OPS
from run152 import ENV,PY,B
def command(pid):
    f=Path('/proc')/str(pid)/'cmdline'
    try:
        return f.read_bytes().decode(errors='replace').split('\0')[:-1] if f.stat().st_uid==os.getuid() else []
    except OSError:return []
def activate():
    W.mkdir(exist_ok=True)
    assert not (W/'armed.json').exists()
    src=M/'resume152.py'
    ori=src.read_text()
    assert hashlib.sha256(src.read_bytes()).hexdigest()==read(G/'handoff154/queued.json')['entry']
    assert not (S/'overall.json').exists() and not (NOW/'verified.json').exists()
    assert len(read(S/'selected152.json'))==15 and len(read(NOW/'plan.json')['lanes'])==16
    write(W/'resume154.py.original',ori)
    shim="""from pathlib import Path
import os,sys,subprocess,time
M=Path(__file__).resolve().parent
if sys.argv[1]=='run':
    from run152 import ENV,PY,B,stage
    W=M.parent/'handoff155'
    stage('switch155',widths=[24,16],resume=45000)
    for attempt in range(3):
        with (W/'control.log').open('ab')as f:
            r=subprocess.run([PY,'-Bu',M/'switch155.py','take'],env=ENV,cwd=B,stdout=f,stderr=f)
        if not r.returncode:break
        time.sleep(45)
    r.check_returncode()
    subprocess.run([PY,'-Bu',M/'extension154.py','execute'],check=True)
    if (W/'careful.json').exists():
        stage('careful155',steps=44000,groups=3)
        subprocess.run([PY,'-Bu',M/'careful155.py','run'],env=ENV,cwd=B,check=True)
os.execv(sys.executable,[sys.executable,'-Bu',str(M/'resume152original154.py'),*sys.argv[1:]])
"""
    compile(shim,'resume152.py','exec')
    # Identify only this active lease. Keep its owner, all other jobs and the next launch intact.
    live={int(p.name):command(p.name)for p in Path('/proc').iterdir()if p.name.isdigit()}
    driver,=[n for n,v in live.items() if str(M/'style_eval152.py') in v and 'run' in v and v[-1]==read(NOW/'plan.json')['model']]
    parent=int(Path('/proc',str(driver),'stat').read_text().split(') ')[1].split()[1])
    assert command(parent)[-2:]==[str(M/'run152.py'),'go']
    lanes={n:v for n,v in live.items()if (str(G/'native141/group141.py')in v and 'worker' in v and str(NOW)in v and v[-2] in ('5','6'))}
    assert sorted(int(v[-1])for v in lanes.values())==list(range(16))
    assert all(read(Path(G/'handoff152/saved.json'))['step']==34000 for _ in [0])
    print('owner',parent,'driver',driver,len(lanes),'validated',flush=True)
    if sys.argv[1]=='check':return
    write(src,shim)
    assert src.read_text()==shim and command(driver)==live[driver]
    write(W/'armed.json',dict(at=time.time(),old=driver,parent=parent,widths=[24,16],cards=[5,6]))
    # Interrupt the precise evaluator. Its ExitStack closes both model services and its 8 direct workers.
    # The extra 8 were started inside the original workers and need their own termination.
    os.kill(driver,signal.SIGINT)
    for n,v in lanes.items():
        if int(v[-1])>=8 and command(n)==v:
            try:os.kill(n,signal.SIGTERM)
            except ProcessLookupError:pass
    print('handoff requested',flush=True)
if __name__=='__main__':
    subprocess.run([PY,'-Bu',M/'switch155.py','dry'],env=ENV,cwd=B,check=True)
    activate()
