"""RPent native baseline. No GAR, teacher, reference trajectory or task oracle is sent to Astra."""
from pathlib import Path
import json,os,sys,time,subprocess,hashlib,traceback
from concurrent.futures import ThreadPoolExecutor
W=Path(__file__).resolve().parent
H=W.parents[1]/'handoff182'
D=H/'pi187/pure188'
S=H/'astra187/v2/pure188'
B=W.parents[4]
read=lambda p:json.loads(p.read_bytes())
def save(f,d):
    tmp=f.with_suffix('.tmp.'+str(os.getpid()))
    tmp.write_text(json.dumps(d,ensure_ascii=False,allow_nan=False))
    tmp.replace(f)
def panel():
    rows=read(H/'pi187/mid50/paired-report.json')['rows']
    assert len(set((r[0],r[1]) for r in rows))==len(rows)==240
    assert all(sum(r[0]==i for r in rows)==48 for i in range(5))
    for t,s,*_ in rows:
        r=read(H/f'native186/scores/{t}/5/{s}/result.json')
        assert r['seed']==s and r['limit']==[700,800,700,800,500][t]
        yield dict(t=t,s=s,limit=r['limit'],text=r['text'],task=r['task'])
def make(cfg,gpu,live):
    assert gpu in (5,6)
    src=read(W/'rpent-template188.json')
    worker=src['worker']
    start=worker.index('raw=B/')
    end=worker.index('assets=validate_root')
    opt=dict(task_name=cfg['task'],seed=cfg['s'],task_config='demo_clean',max_episode_steps=cfg['limit'])
    worker=worker[:start]+'cfg='+repr(opt)+'\n'+worker[end:]
    worker=worker.replace("['actual_seed']==0","['actual_seed']==cfg['seed']").replace('seed=0,seed_mode','seed=cfg["seed"],seed_mode')
    worker=worker.replace('initial_env_seeds[0]==0','initial_env_seeds[0]==cfg["seed"]').replace('700',str(cfg['limit'])).replace("out=B/'results'/('rpent186-drawer0-'","out=target/('tool-'")
    worker=worker.replace('scene="drawer-0"','scene=cfg["task_name"]')
    t,s=cfg['t'],cfg['s']
    dest=D/f'{t}-{s}'
    if live:
        worker=worker[:worker.index('def emit(')]+(W/'rpc188.py').read_text()+'\n'+worker[worker.index('if not live:\n    import inspect'):]
        worker=worker.replace('if not live:\n    import inspect','if not live:\n    import inspect')
    ctx=dict(gpu=gpu,live=live,cold=False,TASK=cfg['text'],OPTIONS=src['options'],NAMES=src['names'],scene=cfg,root=str(dest),channel=str(S))
    if live:
        # Final result is published from emit, followed by kit.close and facade.close.
        # Avoid running the renderer's process-global destructors a second time.
        assert worker.rstrip().endswith('finally:facade.close()')
        worker+="\nimport sys\nsys.stdout.flush();sys.stderr.flush();os._exit(0)\n"
    pre='\n'.join(f'{k}={v!r}'for k,v in ctx.items())+'\n'
    full=pre+src['validate']+'\n'+worker
    compile(full,'native188','exec')
    boot=src['boot'].replace('or float(used)>1024','or float(used)>69000')
    parent=pre+f"BASE={str(B)!r}\nEXE={src['exe']!r}\nprogram={full!r}\n"+boot
    compile(parent,'native188_boot','exec')
    return ['python3','-Bu','-c',parent]
def ready():
    return (S/'pc-pi').exists() and time.time()-(S/'pc-pi').stat().st_mtime<180
def check():
    D.mkdir(exist_ok=True);S.mkdir(exist_ok=True)
    jobs=list(panel())
    assert (B/'rpent').is_dir()
    for i,case in enumerate(jobs):make(case,5+i%2,True)
    for t in range(5):
        cfg=next(c for c in jobs if c['t']==t)
        p=subprocess.run(make(cfg,5+t%2,False),cwd=B/'rpent',stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=100)
        if p.returncode:raise RuntimeError(p.stdout[-1300:])
        row=json.loads(p.stdout.split('DRWR186 ')[-1].splitlines()[0])
        assert row['kind']=='checked' and row['native_limit']==cfg['limit']
        print(row['scene'],row['native_limit'],row['feedback_steps'],flush=True)
    save(D/'panel.json',jobs)
    print('validated',len(jobs))
def run():
    import fcntl,queue
    with (D/'gate.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert os.getppid()==int((D/'gate').read_text()) and (S/'ready').exists()
        jobs=read(D/'panel.json');assert jobs==list(panel())
        end=lambda z:D/f"{z['t']}-{z['s']}"/'result.json'
        if (D/'done.json').exists():return
        while not all(end(z).is_file()for z in jobs):
            while not ready():time.sleep(10)
            todo=queue.Queue()
            for z in jobs:
                if not end(z).exists():todo.put(z)
            def lane(slot):
                while ready() and not(D/'hold').exists():
                    try:c=todo.get_nowait()
                    except queue.Empty:break
                    f=end(c);f.parent.mkdir(exist_ok=True)
                    with (f.parent/'events.log').open('ab')as stream:
                        status=subprocess.run(make(c,5+slot%2,True),cwd=B/'rpent',stdin=subprocess.DEVNULL,stdout=stream,stderr=stream)
                    if not f.exists():print('incomplete',c['t'],c['s'],status.returncode,flush=True)
            before=todo.qsize()
            with ThreadPoolExecutor(8)as pool:list(pool.map(lane,range(8)))
            if sum(not end(z).exists()for z in jobs)==before:time.sleep(60)
        scores=[read(end(z))for z in jobs]
        assert all((r['t'],r['s'])==(z['t'],z['s']) and r['steps']<=z['limit'] for r,z in zip(scores,jobs))
        save(D/'done.json',dict(protocol='rpent-native188',cases=len(scores),success=sum(r['success']for r in scores),
             tasks=[dict(t=i,calls=sum(r['calls']for r in scores if r['t']==i),success=sum(r['success']for r in scores if r['t']==i))for i in range(5)]))
        (S/'done').touch()
if __name__=='__main__':
    assert sys.argv[1] in ('check','run')
    (check if sys.argv[1]=='check' else run)()
