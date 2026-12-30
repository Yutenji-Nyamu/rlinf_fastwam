import sys,os,json,subprocess,time,fcntl
from pathlib import Path
R=Path(__file__).resolve().parent
M=R.parent
G=M.parent
H=G/'handoff182'
A=H/'astra187'; V=A/'v2'
U=V/'serial187'
U.mkdir(exist_ok=True)
sys.path[:0]=[str(A),str(R)]
import launch187 as launch
from launch187 import ev,w
def now():return time.strftime('%H:%M:%S')
def sendpi(card):
    c=int(card)
    cfg=w.environment(c);rev=next(x['ckpt']for x in w.read(A/'bank.json')if x['policy']=='pi')
    cfg.update(GAR182_REVISION=rev,GAR182_TRIAL_ROWS='12',GAR_BUDGET='4')
    rules=U/f'control{c}.json'
    w.save(rules,dict(routes={str(k):str(U/f'net{c}-channel{k}.jsonl')for k in (5,6,7,8)}))
    ck=w.JOBS/'gar182-five/checkpoints/global_step_180000'
    assert w.revision(ck)==rev
    assert c in (5,6) and not w.ready(58200+c)
    cmd=[w.setting('--pi05-python'),'-Bu',A/'pi_serve187.py','serve',w.O,rules,'--model-path',ck,
         '--rlinf-repo',w.setting('--pi05-rlinf-repo'),'--max-batch','16','--wait-ms','30','--port',58200+c,
         '--metrics',U/f'setup{c}.jsonl']
    return w.launch(False,cmd,cfg,U/f'service{c}.log')
if __name__=='__main__':
    assert int(sys.argv[1])==6
    assert w.ready(58205)
    cfg=w.read(R/'phaseonly187.json')
    assert all(Path('/proc',str(k),'stat').read_text().split()[2]=='T'for k in [3542389,4083864])
    assert Path('/proc/3542397/stat').read_text().split()[2]=='Z'
    pr=sendpi(6)
    print('launched',pr.pid)
    w.save(U/'service.json',dict(pid=pr.pid,owner=os.getpid(),begin=time.time()))
    rc=pr.wait()
    print('exited',rc)
