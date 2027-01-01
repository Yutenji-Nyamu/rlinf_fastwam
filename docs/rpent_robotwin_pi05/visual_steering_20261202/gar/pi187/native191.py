"""Run the original native RPent baseline, alternating tasks, one shared work queue."""
import os,sys,json,time,fcntl,queue,subprocess,random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pure188 as n
D,S=n.D,n.S
def outline():
    bank=n.read(D/'panel.json');assert len(bank)==240 and bank==list(n.panel())
    picks=[[x for x in bank if x['t']==t]for t in range(5)]
    rng=random.Random(187)
    for arr in picks:rng.shuffle(arr)
    return [r for col in zip(*picks)for r in col]
def file(x):return D/f"{x['t']}-{x['s']}"/'result.json'
def mem():
    s=subprocess.check_output(['nvidia-smi','-i','5,6','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=12)
    return {int(a):[int(b),int(c)] for a,b,c in (z.split(',') for z in s.splitlines())}
def live():return n.ready() and not (D/'hold').exists() and not (S/'done').exists()
def run():
    with (D/'gate.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        bank=outline()
        if (D/'done.json').exists():return
        (S/'ready').touch()
        start=time.time()
        seen=[z for z in bank if file(z).exists()]
        n.save(D/'order191.json',dict(at=start,old=[[z['t'],z['s']] for z in seen],order=[[z['t'],z['s']]for z in bank if z not in seen]))
        for attempt in range(2):
            todo=queue.Queue()
            for z in bank:
                if not file(z).exists():todo.put(z)
            if not live() or todo.empty():break
            init=todo.qsize()
            def lane(slot):
                gpu=5+slot%2
                # Start four environments per GPU and ramp up in pairs, constrained by actual use.
                time.sleep((slot//2)*2 if slot<8 else 75+10*((slot-8)//2))
                while live():
                    if todo.empty():return
                    if slot>=8 and mem()[gpu][0]>63000:return
                    try:x=todo.get_nowait()
                    except queue.Empty:return
                    f=file(x);f.parent.mkdir(exist_ok=True)
                    then=time.time()
                    with (f.parent/'events.log').open('ab')as log:
                        status=subprocess.run(n.make(x,gpu,True),cwd=n.B/'rpent',stdin=subprocess.DEVNULL,stdout=log,stderr=log)
                    print('native',slot,x['t'],x['s'],status.returncode,round(time.time()-then,1),f.is_file(),flush=True)
                    if not f.is_file():return
            slots=min(init,16)
            with ThreadPoolExecutor(slots)as pool:
                futures=[pool.submit(lane,i)for i in range(slots)]
                while not all(f.done()for f in futures):
                    try:
                        m=mem()
                        with (D/'progress191.jsonl').open('a')as f:
                            print(json.dumps(dict(at=time.time(),left=todo.qsize(),active=sum(not b.done() for b in futures),complete=sum(file(x).is_file()for x in bank),gpu=m)),file=f)
                    except (OSError,subprocess.SubprocessError):pass
                    time.sleep(10)
                for f in futures:f.result()
            if sum(not file(x).is_file()for x in bank)==init:break
        if not all(file(x).exists()for x in bank):raise RuntimeError('partial native panel; preserve all receipts')
        rows=[n.read(file(x))for x in bank]
        assert all((r['t'],r['s'])==(z['t'],z['s']) and r['steps']<=z['limit'] and r['calls']==len(r['history'])for r,z in zip(rows,bank))
        n.save(D/'done.json',dict(protocol='rpent-native188',cases=len(rows),success=sum(r['success']for r in rows),seconds_new=time.time()-start,
             tasks=[dict(t=i,calls=sum(r['calls']for r in rows if r['t']==i),success=sum(r['success']for r in rows if r['t']==i))for i in range(5)]))
        (S/'done').touch()
if __name__=='__main__':
    if sys.argv[1]=='run':run()
    elif sys.argv[1]=='check':
        jobs=outline()
        assert n.ready() and (S/'pc-pi').read_bytes()==b'gar190'
        for i,c in enumerate(jobs):n.make(c,5+i%2,True)
        print('panel ready',len(jobs),sum(file(c).exists()for c in jobs))
    else:raise ValueError
