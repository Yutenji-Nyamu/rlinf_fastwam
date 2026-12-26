"""Serial task queue with a resident GAR per GPU, dynamic scene dispatch and exact replay auditing."""
from pathlib import Path
import sys,fcntl,time,os,json,hashlib,subprocess,contextlib,socket,signal,statistics,collections,traceback
A=Path(__file__).resolve().parent
M=A.parent;G=M.parent;B=G.parents[2];D=M/'multi181';E=G/'eval182ext';W=G/'handoff182';O=B/'ops'
sys.path[:0]=list(map(str,[D,O,M,E]))
import queue181 as base
from size_runtime import AP,environment,setting
from size_official_cohort import save,read,digest
from run152 import JOBS
from cfg152 import STYLES
from handoff158 import Q
TASKS=read(D/'order.json')[:5]
CARDS=(5,6)
def revision(path):
    h=hashlib.sha256()
    with (path/'actor/model_state_dict/full_weights.pt').open('rb')as f:
        while block:=f.read(2**24):h.update(block)
    return h.hexdigest()
def note(out,stage,**fields):
    info=dict(stage='gar182_'+stage,order=read(A/'priority.json')['schedule'],pid=os.getpid(),
              local=base.tm(),time=time.time(),output=str(out),cards=list(CARDS),**fields)
    save(out/'status.json',info);save(Q,info)
    with (out/'log.jsonl').open('a')as f:print(json.dumps(info),file=f)
    print(info['local'],stage,fields,flush=True)
def ready(port):
    try:
        with socket.create_connection(('127.0.0.1',port),timeout=1):return True
    except OSError:return False
def idle():
    until=time.time()+150
    while time.time()<until:
        if all(x[1]<512 for x in base.resources()['gpu']):return
        time.sleep(2)
    raise RuntimeError('Dedicated cards not released')
def end(pr):
    if pr.poll() is None:
        pr.terminate()
        try:pr.wait(25)
        except subprocess.TimeoutExpired:pr.kill();pr.wait()
def launch(client,cmd,cfg,log):
    cfg.update(PYTHONFAULTHANDLER='1',OPENBLAS_NUM_THREADS='1')
    cfg['PYTHONPATH']+=os.pathsep+str(O)
    with log.open('ab')as f:
        proc=subprocess.Popen([str(k) for k in cmd],cwd=B/'rpent',env=cfg,stdin=subprocess.PIPE if client else subprocess.DEVNULL,stdout=f,stderr=f)
    log.with_suffix('.pid').write_text(str(proc.pid))
    return proc
class Resident(dict):
    def __init__(self):
        super().__init__()
        self.workers={}
    def assign(self,c,k,folder,t):
        pr=self.workers.get(k)
        fresh=pr is None or pr.poll() is not None
        log=folder/(k+'.log');log.touch()
        if fresh:
            cfg=environment(c);cfg['SIM_TWIN_TASK']=TASKS[t]
            pr=launch(True,[AP,'-Bu',A/'rollout182.py','serve',k],cfg,log)
            self.workers[k]=pr
        pr.stdin.write((str(folder)+'\n').encode());pr.stdin.flush()
        return pr,fresh
    def release(self):
        for p in self.workers.values():
            if p.poll() is None:
                with contextlib.suppress(BrokenPipeError):p.stdin.close()
        for p in self.workers.values():
            try:p.wait(12)
            except subprocess.TimeoutExpired:end(p)

@contextlib.contextmanager
def servers(out,path,rev,width):
    out.mkdir(parents=True,exist_ok=True)
    idle()
    procs=Resident()
    start=time.monotonic()
    try:
        for card in CARDS:
            port=58200+card
            with socket.socket()as sock:sock.bind(('127.0.0.1',port))
            cfg=environment(card)
            cfg.update(GAR182_REVISION=rev,GAR182_TRIAL_ROWS=str(width),GAR_BUDGET='4')
            rules=out/f'control{card}.json'
            save(rules,dict(routes={str(k):str(out/f'net{card}-channel{k}.jsonl')for k in (5,6,7,8)}))
            cmd=[setting('--pi05-python'),'-Bu',E/'eval142_policy.py','serve',O,rules,'--model-path',path,
                 '--rlinf-repo',setting('--pi05-rlinf-repo'),'--max-batch','16','--wait-ms','30','--port',port,
                 '--metrics',out/f'setup{card}.jsonl']
            procs[card]=launch(False,cmd,cfg,out/f'service{card}.log')
        while True:
            if any(pr.poll() is not None for pr in procs.values()):raise RuntimeError('Read service log')
            if time.monotonic()-start>480:raise TimeoutError('Serving')
            if all(ready(58200+c)for c in CARDS):break
            time.sleep(2)
        save(out/'model.json',dict(name=path.name,sha256=rev,width=width,seconds=time.monotonic()-start))
        yield procs
    finally:
        procs.release()
        for pr in procs.values():end(pr)
def receipts(out,t,chs,seeds,rev,bank):
    left=[];results=[]
    for seed in seeds:
        missing=[]
        for ch in chs:
            path=out/str(t)/str(ch)/str(seed)
            if not (path/'result.json').exists():missing.append(ch);continue
            r=read(path/'result.json')
            assert (r['task'],r['seed'],r['channel'])==(TASKS[t],seed,ch)
            assert r['checkpoint']==rev and r['scenes']==bank['sha256']and r['errors']==0
            assert (path/'tape.npz').stat().st_size>0 and r['calls'][-1]['end']==r['steps']
            assert (r['success']and r['steps']<=r['limit'])or r['steps']==r['limit']
            results.append(r)
        if missing:left.append([seed,missing])
    return left,results
def wave(out,services,t,jobs,lanes,rev):
    folder=out/f"clients-{t}-{time.time_ns()}";folder.mkdir()
    save(folder/'work.json',dict(task=t,jobs=jobs,revision=rev,out=str(out),prime=out.name=='prime'))
    (folder/'next').write_text('0')
    procs={};pids={};start=time.time();errors=[]
    def client(c,i):
        k=f'{c}-{i}'
        pr,fresh=services.assign(c,k,folder,t)
        procs[k]=pr;pids.setdefault(k,[]).append(pr.pid);save(folder/'pids.json',pids)
        if fresh:time.sleep(.65)
    req=sum(len(chs)for _,chs in jobs)
    def count():
        return sum((out/str(t)/str(ch)/str(seed)/'result.json').is_file()for seed,chs in jobs for ch in chs)
    try:
        for i in range(min(len(jobs),lanes)):
            client(CARDS[i%2],i//2)
        while procs:
            stats=base.resources()
            if (A/'hold.eval').exists()or stats['free_host_GiB']<64 or stats['free_data_GiB']<20 or max(x[1]for x in stats['gpu'])>79700:
                (folder/'stop').touch()
            if any(p.poll() is not None for p in services.values()):raise RuntimeError('Service closed unexpectedly')
            for k,pr in list(procs.items()):
                code=0 if (folder/(k+'.done')).exists()else pr.poll()
                if code is None:
                    if time.time()-(folder/(k+'.log')).stat().st_mtime>900:
                        end(pr);code='stalled'
                    else:continue
                procs.pop(k)
                if code!=0:
                    errors.append((k,code))
                    if len(errors)>max(2,lanes//2):raise RuntimeError('Multiple worker errors, review '+folder.name)
                    if not(folder/'stop').is_file()and int((folder/'next').read_text()or 0)<len(jobs):
                        c,i=map(int,k.split('-'));client(c,i)
            r=dict(task=TASKS[t],wave=folder.name,lanes=lanes,active=len(procs),elapsed=round(time.time()-start,2),target=req,done=count(),failures=errors,**stats)
            save(folder/'current.json',r)
            with (folder/'resources.jsonl').open('a')as f:print(json.dumps(dict(time=time.time(),**r)),file=f)
            note(out,'evaluation',**r)
            if procs:time.sleep(2 if count()>=req-4 else 7)
    finally:
        (folder/'stop').touch()
        for pr in procs.values():end(pr)
    return folder
def group(out,t,filters,services,lanes,rev,size=192):
    bank=read(D/'tasks'/TASKS[t]/'bank.json')
    assert len(set(bank['seeds']))==192 and digest(bank['by_seed'])==bank['sha256']
    seeds=bank['seeds'][:size];made=[];total=len(filters)*size
    for k in range(6):
        left,results=receipts(out,t,filters,seeds,rev,bank)
        if not left:break
        if (A/'hold.eval').exists():raise RuntimeError('Paused')
        made.append(wave(out,services,t,left,lanes,rev))
    left,results=receipts(out,t,filters,seeds,rev,bank)
    if left:raise RuntimeError('Unfinished scene claims')
    assert len(results)==total
    resources=[json.loads(line)for d in out.glob(f'clients-{t}-*')if(d/'resources.jsonl').exists()
               for line in (d/'resources.jsonl').read_text().splitlines()]
    summary=[]
    for ch in filters:
        rs=[r for r in results if r['channel']==ch];valid=[r['steps']for r in rs if r['success']]
        seen=set(bank['training_scene_overlap'])
        ticks=[p['audit']or{}for r in rs for p in r['events']]
        entry=dict(task=TASKS[t],style=STYLES[ch][0],n=len(rs),success=len(valid),
                   seen=sum(r['seed']in seen for r in rs),success_seen=sum(r['seed']in seen and r['success'] for r in rs),
                   median=statistics.median(valid)if valid else None,
                   calls=sum(len(r['calls'])for r in rs),requests=len(ticks),
                   widths=dict(collections.Counter(x.get('network_rows',0)for x in ticks)),compares=sum('width_match'in x for x in ticks),
                   unequal=sum(x.get('width_match')is False for x in ticks),
                   timing={s:round(statistics.median(r[s]for r in rs),3) for s in ['reset_s','wall','preview_s','execution_s','policy_s','pixels_s']})
        assert entry['n']==size
        save(out/str(t)/str(ch)/'verified.json',entry)
        summary.append(entry)
    times=[read(p)for p in out.glob(f'clients-{t}-*/current.json')]
    wall=sum(r['elapsed']for r in times)
    peak=[max(r['gpu'][i][1]for r in resources)for i in range(2)]
    row=dict(task=t,conditions=summary,wall=wall,seconds192=wall*192/total,total=total,peak_mib=peak,
             min_host=min(x['free_host_GiB']for x in resources),lanes=lanes,
             affected=sum(len(r['failures'])for r in times))
    save(out/str(t)/'profile.json',row)
    print('PROFILE',row,flush=True)
    return row
def proof(path,tag,mode):
    out=W/tag;out.mkdir(parents=True,exist_ok=True)
    rev=revision(path)
    cases=[(0,[5],48)] if mode=='bench' else [(i,[5,6,7,8],2)for i in range(5)]
    results=[]
    with servers(out,path,rev,12)as p:
        # Condition both timings on the same hot workers. Keep all cold-start cost visible.
        if mode=='bench':
            prime=out/'prime';prime.mkdir(exist_ok=True)
            group(prime,0,[5],p,24,rev,24)
        for t,chs,n in cases:
            for lanes in ([16,24]if mode=='bench'else[4]):
                sub=out/f'lanes-{lanes}';sub.mkdir(exist_ok=True)
                results.append(group(sub,t,chs,p,lanes,rev,n))
    if mode=='bench':
        a,b=results
        bank=read(D/'tasks'/TASKS[0]/'bank.json')
        keys=['images','states','world','commands','proposal','raw','intrinsic','extrinsic']
        report=[]
        for seed in bank['seeds'][:48]:
            left,right=[read(out/f'lanes-{k}/0/5/{seed}/result.json')for k in [16,24]]
            report.append(dict(seed=seed,score=(left['success'],left['steps'])==(right['success'],right['steps']),
                           mismatch=[k for k in keys if left['hashes'][k]!=right['hashes'][k]]))
        save(out/'pairs.json',report)
        assert all(x['score'] and not x['mismatch']for x in report)
        selected=min(results,key=lambda s:s['wall'])['lanes']
        save(W/'eval-profile.json',dict(rev=rev,report=tag,rows=results,lanes=selected))
    save(out/'passed.json',dict(profiles=results))
    note(out,'probe_done',tag=tag)
def cpu_pairs(mode):
    """Use CPU while the two cards execute real episodes. The pipeline joins or resumes by receipt."""
    out=W/mode/'follow'
    out.mkdir(parents=True,exist_ok=True)
    if (out/'done.json').exists():return None
    paths=[G/'train174-32-12',G/'apply141',E,G/'native141',O,B/'inference',B/'training',B/'rlinf',
           B/'rlinf/docs/rpent_robotwin_pi05/visual_steering_20261202/gar']
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH=os.pathsep.join(map(str,paths)),
             JAX_PLATFORMS='cpu',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',USE_TF='0')
    with (out/'activity.log').open('ab')as log:
        proc=subprocess.Popen([sys.executable,'-Bu',str(A/'follow182.py'),mode],cwd=A,env=env,
                              stdin=subprocess.DEVNULL,stdout=log,stderr=log)
    (out/'activity.pid').write_text(str(proc.pid))
    return proc
def formal(mode):
    job=JOBS/('gar182-five' if mode=='joint'else 'gar182-drawer')
    last,best,ninety=read(job/'retention118.json')['evaluation']
    assert last==(15000 if mode=='joint'else 100000)and ninety==last*.9 and len(set((last,best,ninety)))==3
    pairs=cpu_pairs(mode)
    basefolder=W/mode/'scores'
    cfg=read(W/'eval-profile.json')
    lanes=cfg['lanes'];steps=[(best,[5,6,7,8]),(last,[5]),(ninety,[5])]
    summary=[]
    for step,conditions in steps:
        path=job/'checkpoints'/f'global_step_{step}'
        root=basefolder/str(step);root.mkdir(exist_ok=True,parents=True)
        rev=revision(path)
        with servers(root,path,rev,12)as services:
            for t in range(5 if mode=='joint' else 1):
                r=group(root,t,conditions,services,lanes,rev)
                summary.append(dict(ckpt=step,**r))
                save(basefolder/'results.json',summary)
        idle()
    n=sum(q['total']for q in summary)
    assert n==(5760 if mode=='joint' else 1152)
    save(basefolder/'done.json',dict(at=time.time(),rollouts=n))
    note(basefolder,'scored',mode=mode,episodes=n)
    if pairs is not None:print('follow CPU exit',pairs.wait(),flush=True)
def main():
    mode=sys.argv[1];assert mode in ('bench','dry','joint','single')
    assert (D/'pause').exists()and not(A/'hold.eval').exists()
    W.mkdir(exist_ok=True)
    with (Q.parent/'owner.lock').open('a+')as f:
        fcntl.flock(f,fcntl.LOCK_NB|fcntl.LOCK_EX)
        assert read(Q)['stage'].startswith('gar182_')
        if mode in ('bench','dry'):
            proof(JOBS/'gar174-one/checkpoints/global_step_90000',sys.argv[2],mode)
        else:formal(mode)
if __name__=='__main__':main()
