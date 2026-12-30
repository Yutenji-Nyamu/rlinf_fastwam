"""Continue X186 with a dedicated, resumable comparison of the frozen checkpoints."""
import fcntl, hashlib, os, sys, tempfile, time
from pathlib import Path
from unittest.mock import patch
D=Path(__file__).resolve().parent
L=D.parent
sys.path.insert(0,str(L))
import switch50_186 as current
import eval185 as ev
from dispatch186 import A,H,read,save,s
w,mid=ev.w,ev.mid
steps=(30000,48500)
queue=['X186 reactive 5x48 at '+str(k) for k in steps]
flag=A/'hold.eval'
token='X186-187-resize-after-double-oom-142718'
def select(step):
    assert step in steps
    file=current.run/f'step-{step:06}.pt'
    with file.open('rb')as f:rev=hashlib.file_digest(f,'sha256').hexdigest()
    assert read(D/'independent.json')[file.name]['sha256']==rev
    return file,rev,current.out/'eval'/file.stem

def compare(step):
    checkpoint,rev,root=select(step)
    if (root/'paired187.json').exists():
        rec=read(root/'paired187.json')
        assert rec['revision']==rev and rec['n']==240
        return
    primary=root/'scores/reactive'
    primary.mkdir(parents=True,exist_ok=True)
    raw=w.launch
    def launch(client,cmd,cfg,log):
        assert client and cmd[2].name=='rollout182.py'
        cmd[2]=ev.D/'evalworker.py'
        cfg['X185_SOCKET']=os.environ['X185_SOCKET']
        cfg['SOLVER_CACHE_VERIFIED']=str(ev.M.parents[2]/'solver-cache-verified.json')
        cfg['PYTHONPATH']+=os.pathsep+str(ev.M/'multi181')
        return raw(client,cmd,cfg,log)
    def note(out,stage,**fields):
        save(root/'current.json',dict(time=time.time(),stage=stage,pid=os.getpid(),**fields))
        print(time.strftime('%H:%M:%S'),step,stage,fields,flush=True)
    w.idle()
    panel=read(H/'mid182/panel.json')
    rows=[]
    with tempfile.TemporaryDirectory(dir='/tmp',prefix='x187-')as spot, patch.dict(os.environ,{'X185_SOCKET':spot}),patch.object(w,'launch',launch),patch.object(w,'note',note):
        pool=w.Resident()
        try:
            start=time.monotonic()
            for c in w.CARDS:
                pool[c]=ev.parallel(checkpoint,rev,None,c,'infer185.py',root/f'service{c}.log')
            while not all((Path(spot)/str(c)).is_socket()for c in w.CARDS):
                if any(x.poll()is not None for x in pool.values()) or time.monotonic()-start>480:
                    raise RuntimeError('check evaluation service logs')
                time.sleep(1)
            for t,task in enumerate(w.TASKS):
                with mid.match(t,w.D/'tasks'/task/'bank.json'):
                    w.group(primary,t,[5],pool,16,rev,48,same_model=True,
                            history=panel.get(task,{}).get('reactive',{}))
                seeds=mid.PANEL[t]['seeds']
                left,rr=w.receipts(primary,t,[5],seeds,rev,mid.bank(t))
                assert not left and len(rr)==48 and [r['seed'] for r in rr]==seeds
                assert all(r['space']=='ee' and r['reactive'] and r['settle']==200 for r in rr)
                rows.append(dict(task=task,n=48,success=sum(r['success'] for r in rr),
                                 stable=sum(r['success'] and r['stable'] for r in rr),
                                 failures=[r['seed'] for r in rr if not r['success']]))
                save(root/'partial187.json',dict(revision=rev,rows=rows))
        finally:
            pool.release()
            for item in pool.values():w.end(item)
    assert len(rows)==5
    save(root/'paired187.json',dict(revision=rev,step=step,n=240,rows=rows))
def schedule():
    a,q=read(A/'priority.json'),read(s.Q)
    assert q['cards']==[5,6] and a['schedule']==q['order']
    before=[x for x in q['order']if x not in queue]
    assert '50k three extra styles' in before[2] and 'pi185 resume' in before[3]
    order=before[:3]+queue+before[3:]
    if order!=q['order']:
        save(A/'priority.json',dict(a,schedule=order))
        save(s.Q,dict(q,order=order))
    print('queue',order,flush=True)
def main(execute):
    current.old.check()
    assert w.CARDS==(5,6) and len(w.TASKS)==5
    assert (D/'bench.done').exists()
    assert not flag.exists() or flag.read_text()==token
    for k in steps:
        print(k,select(k)[1],flush=True)
    print('receipt',len(list((ev.OUT/'eval/step-050000/scores').rglob('result.json'))),flush=True)
    if not execute:return
    schedule()
    print('waiting for capture and teacher',flush=True)
    while not (H/'recover187/gpu.done').is_file():time.sleep(3)
    with (L/'extend.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        current.old.check()
        w.idle()
        if flag.exists():
            assert flag.read_text()==token
            flag.rename(A/'released-187-142718')
        original=ev.evaluate
        def run():
            outcome=original()
            for step in steps:compare(step)
            return outcome
        with patch.object(ev,'evaluate',run):
            current.proceed()

if __name__=='__main__':
    assert sys.argv[1:]in (['run'],['audit'])
    with (D/'schedule.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(sys.argv[1]=='run')
