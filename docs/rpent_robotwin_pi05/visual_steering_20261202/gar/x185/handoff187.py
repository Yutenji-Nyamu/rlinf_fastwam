"""One dual-card RPent pilot at a capture boundary, then the full paired panel."""
import fcntl,os,subprocess,sys,time,json
from pathlib import Path
here=Path(__file__).resolve().parent
L=here.parent
sys.path.insert(0,str(L))
import switch50_186 as owner
from dispatch186 import A,H,read,save,s
from eval185 import w
agent=H/'astra187'
cap=H/'recover187'
pilot=cap/'pilot.done'
entry='Astra v2: pi182 180k + X186 50k, 5x48 per backbone'
def launch(small):
    owner.old.check()
    w.idle()
    assert (agent/'v2/ready').is_file()
    assert w.CARDS==(5,6)
    args=[sys.executable,'-Bu','launch187.py','v2']+(['pilot']if small else [])
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='5,6',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
             OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1',GAR185_HOME=str(owner.out.parent))
    print(time.ctime(),args,flush=True)
    rc=subprocess.run(args,cwd=agent,env=env,stdin=subprocess.DEVNULL).returncode
    w.idle()
    count=len(list((agent/'v2/live').glob('*/result.json')))
    pair=all((agent/'v2/live'/('0-816-'+side)/'result.json').is_file()for side in ['pi','x'])
    print(time.ctime(),rc,count,pair,flush=True)
    info=dict(rc=rc,n=count,pair=pair,when=time.time())
    save(here/('pilot187.json'if small else 'live187.json'),info)
    return rc==0 and pair and (small or count==480)
def queue(active):
    a,q=read(A/'priority.json'),read(s.Q)
    assert q['cards']==[5,6] and q['order']==a['schedule']
    order=[k for k in q['order']if k!=entry]
    if active:order.insert(0,entry)
    save(A/'priority.json',dict(a,schedule=order))
    save(s.Q,dict(q,order=order))
    print(time.ctime(),order,flush=True)
def once():
    owner.old.check()
    assert not (cap/'gpu.done').exists()
    with (L/'extend.lock').open('a+')as ticket:
        fcntl.flock(ticket,fcntl.LOCK_EX|fcntl.LOCK_NB)
        queue(True)
        try:
            if not pilot.exists():
                print('ready to receive pilot',flush=True)
                while not (cap/'pilot.ready').is_file() and not (cap/'gpu.done').is_file():time.sleep(2)
                try:
                    if not launch(True):print('pilot needs repair',flush=True)
                finally:
                    save(pilot,dict(time=time.time()))
            print('waiting for completed camera and teacher pass',flush=True)
            while not (cap/'gpu.done').is_file():time.sleep(3)
            if not launch(False):
                print('panel incomplete: preserve receipts and release to standard queue',flush=True)
        finally:queue(False)
if __name__=='__main__':once()
