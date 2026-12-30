"""Run after the existing owner dispatcher has acquired its GPU lease. No queue mutation."""
import sys,os,time,tempfile,hashlib,fcntl,collections,signal,contextlib,json
from pathlib import Path
here=Path(__file__).resolve().parent
G=here.parents[1];X=G/'review146/xlong186'
sys.path[:0]=[str(X)]
import eval185 as ev
w=ev.w
def launch_pi(dest,rev):
    cfg=w.environment(5);cfg.update(GAR182_REVISION=rev,GAR182_TRIAL_ROWS='12',GAR_BUDGET='4')
    rules=dest/'control5.json'
    w.save(rules,dict(routes={str(k):str(dest/f'net5-channel{k}.jsonl')for k in (5,6,7,8)}))
    ck=w.JOBS/'gar182-five/checkpoints/global_step_180000'
    assert w.revision(ck)==rev
    if w.ready(58205):raise RuntimeError('GAR port is in use')
    cmd=[w.setting('--pi05-python'),'-Bu',here/'pi_serve187.py','serve',w.O,rules,'--model-path',ck,
         '--rlinf-repo',w.setting('--pi05-rlinf-repo'),'--max-batch','16','--wait-ms','30','--port',58205,
         '--metrics',dest/'setup5.jsonl']
    return w.launch(False,cmd,cfg,dest/'service5.log')
def launch_x(dest,rev):
    ck=ev.OUT/'run/step-050000.pt'
    with ck.open('rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==rev
    return ev.parallel(ck,rev,None,6,'infer185.py',dest/'service6.log')
def work(card,key,root):
    cfg=w.environment(card);t=int(key[0])
    cfg.update(SIM_TWIN_TASK=w.TASKS[t],X185_SOCKET=os.environ['X185_SOCKET'],
               SOLVER_CACHE_VERIFIED=str(ev.M.parents[2]/'solver-cache-verified.json'))
    cfg['PYTHONPATH']+=os.pathsep+str(ev.M/'multi181')
    return w.launch(True,[w.AP,'-Bu',here/'live187.py',key,root/'spool'],cfg,root/(key+'.log'))
def online(spool,sides=('pi','x')):
    return all((spool/('pc-'+side)).exists() and time.time()-(spool/('pc-'+side)).stat().st_mtime<180 for side in sides)
def activity(root,key):
    folder=root/'live'/key
    return max([p.stat().st_mtime for p in [root/(key+'.log'),folder/'trace.json',folder/'executed.npz',folder] if p.exists()]+[0])
def expired(root,key,started,active,now):
    # The reviewer may be busy serving other pending scenes. Do not penalize a queued
    # case until its own 900s transport deadline. Retain the 360s no-progress guard
    # for an entire side but release just the oldest blocked case, not its siblings.
    def changed(k):return max(started[k],activity(root,k))
    if now-changed(key)>900:return True
    same=[k for k,(s,_)in active.items()if s==active[key][0]]
    return now-max(map(changed,same))>360 and key==min(same,key=changed)
def stop_signal(signum,fr):
    raise InterruptedError(signum)
def run(mode,pilot):
    root=here/mode
    spool=root/'spool'
    panel=w.read(here/'bank.json')
    assert len(panel)==480
    revision={i['policy']:i['ckpt'] for i in panel}
    cards={'pi':5,'x':6}
    queues={k:collections.deque()for k in cards}
    for i in panel:
        side=i['policy']
        key=f"{i['t']}-{i['seed']}-{side}"
        if pilot and (i['t'],i['seed'])!=(0,816):continue
        if not (root/'live'/key/'result.json').exists():queues[side].append(key)
    assert mode in ('v1','v2')
    if not any(queues.values()):return
    if not online(spool,[s for s in cards if queues[s]]):raise RuntimeError('desktop reviewer disconnected')
    w.idle()
    services={};active={};attempt=collections.Counter()
    started={};unresolved={}
    screen=None
    if not pilot and mode=='v2' and (X/'checks187/fast_panel187.py').exists():
        sys.path.append(str(X/'checks187'))
        from fast_panel187 import Screen
        screen=Screen(ev)
    stamp=time.time_ns()
    def defer(side,key,reason):
        retry=attempt[key]<2
        if retry:queues[side].append(key)
        else:unresolved[key]=reason
        entry=dict(time=time.time(),run=stamp,side=side,key=key,attempt=attempt[key],reason=reason,retry=retry)
        with (root/'worker-errors.jsonl').open('a')as stream:print(json.dumps(entry),file=stream)
        w.save(root/'incomplete.json',dict(run=stamp,unresolved=unresolved))
        print(time.ctime(),key,reason,'retry at tail'if retry else 'preserved for resume',flush=True)
    for c in cards.values():(root/f'card{c}.released').unlink(missing_ok=True)
    signal.signal(signal.SIGTERM,stop_signal)
    try:
        if queues['x']:services['x']=launch_x(root,revision['x'])
        if queues['pi']:services['pi']=launch_pi(root,revision['pi'])
        began=time.monotonic()
        while ('pi'in services and not w.ready(58205))or('x'in services and not(Path(os.environ['X185_SOCKET'])/'6').is_socket()):
            if any(pr.poll()!=None for pr in services.values())or time.monotonic()-began>500:raise RuntimeError('service failed')
            time.sleep(1)
        while active or any(queues.values()):
            if any(pr.poll()!=None for pr in services.values()):raise RuntimeError('service exited')
            for key,(side,pr) in list(active.items()):
                timeout=False
                if pr.poll() is None:
                    if not expired(root,key,started,active,time.time()):continue
                    timeout=True
                    w.end(pr)
                del active[key]
                started.pop(key)
                if not (root/'live'/key/'result.json').exists():
                    defer(side,key,'stalled worker' if timeout else f'worker returned {pr.returncode}')
                print(time.ctime(),key,pr.returncode,'pending',[len(v) for v in queues.values()],flush=True)
            for s in list(services):
                if not queues[s] and all(k!=s for k,v in active.values()):
                    w.end(services.pop(s))
                    w.save(root/f'card{cards[s]}.released',dict(time=time.time(),pilot=pilot,side=s))
            if screen is not None:screen.tick(root,queues['x'],services)
            if not online(spool,services):raise RuntimeError('reviewer disconnected')
            if int(time.time())%5==0:
                w.save(root/'progress.json',dict(time=time.time(),pilot=pilot,active={k:p.pid for k,(_,p)in active.items()},
                    remaining={s:len(q)for s,q in queues.items()},services={k:p.pid for k,p in services.items()}))
            for side,card in cards.items():
                n=sum(k==side for k,v in active.values())
                if queues[side] and n<dict(x=6,pi=2)[side]:
                    key=queues[side].popleft()
                    attempt[key]+=1
                    # Preserve interrupted evidence before retrying. Only a live scene
                    # with no terminal outcome can ever be in this queue.
                    previous=root/'live'/key
                    if previous.exists():
                        assert not (previous/'result.json').exists()
                        archive=root/'partial'/f'{key}-{stamp}-{attempt[key]}'
                        archive.mkdir(parents=True,exist_ok=False)
                        previous.rename(archive/'live')
                        log=root/(key+'.log')
                        if log.exists():log.rename(archive/'worker.log')
                    try:
                        started[key]=time.time()
                        active[key]=(side,work(card,key,root))
                    except Exception as exc:
                        started.pop(key,None)
                        defer(side,key,'launch '+type(exc).__name__+' '+str(exc)[:120])
                        continue
                    print(time.ctime(),key,'live',flush=True)
            time.sleep(1)
        w.save(root/'progress.json',dict(time=time.time(),pilot=pilot,active={},remaining={'pi':0,'x':0},services={}))
        w.save(root/'incomplete.json',dict(run=stamp,unresolved=unresolved))
        if unresolved:raise RuntimeError(f'{len(unresolved)} incomplete. See {root}/incomplete.json')
        if not pilot:(spool/'done').touch()
    finally:
        signal.signal(signal.SIGTERM,signal.SIG_IGN)
        if screen is not None:screen.close()
        for k,pr in list(active.values()):w.end(pr)
        for pr in services.values():w.end(pr)
def main():
    assert sys.argv[1] in ('v1','v2') and sys.argv[2:] in ([],['pilot'],['audit'])
    mode=sys.argv[1]
    assert w.CARDS==(5,6) and len(w.TASKS)==5
    if sys.argv[2:]==['audit']:
        print('audit',online(here/mode/'spool'),w.JOBS,ev.OUT,len(w.read(here/'bank.json')))
        return
    with (here/'lease.lock').open('a+')as l,tempfile.TemporaryDirectory(prefix='astra187-')as socket:
        fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
        os.environ['X185_SOCKET']=socket
        run(mode,sys.argv[2:]==['pilot'])
    if sys.argv[2:]==['pilot'] and all((here/mode/'live'/('0-816-'+side)/'result.json').exists()for side in ['pi','x']):
        fast=X/'checks187/once_live187.py'
        if fast.is_file():
            import subprocess
            cfg=dict(os.environ)
            cfg.pop('X185_SOCKET',None)
            with (fast.parent/'fast.log').open('ab') as stream:
                rc=subprocess.run([sys.executable,'-Bu',str(fast)],cwd=fast.parent,env=cfg,stdout=stream,stderr=stream)
            print('fast diagnostic',rc,flush=True)
if __name__=='__main__':main()
