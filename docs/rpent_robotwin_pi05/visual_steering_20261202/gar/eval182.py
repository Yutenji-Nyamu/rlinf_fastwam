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
        self.workers.clear()

@contextlib.contextmanager
def servers(out,path,rev,width,pool=None,extras=()):
    out.mkdir(parents=True,exist_ok=True)
    procs=pool if pool is not None else Resident()
    assert not procs
    if procs.workers:
        # Only keep our own waiting physics processes. Reserve space for model reload.
        mine={p.pid for p in procs.workers.values() if p.poll() is None}
        current=subprocess.check_output(['nvidia-smi','-i','5,6','--query-compute-apps=pid',
                       '--format=csv,noheader,nounits'],text=True).splitlines()
        resident={int(i) for i in current if i.strip().isdigit()}
        if not resident or resident-mine or max(x[1] for x in base.resources()['gpu'])>55000-13000*len(extras):
            procs.release()
    if not procs.workers:idle()
    retained=sum(p.poll() is None for p in procs.workers.values())
    start=time.monotonic()
    try:
        entries=[(out,path,rev),*extras]
        for idx,(dest,checkpoint,sha) in enumerate(entries):
            dest.mkdir(parents=True,exist_ok=True)
            for card in CARDS:
                port=58200+10*idx+card
                with socket.socket()as sock:
                    sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
                    sock.bind(('127.0.0.1',port))
                cfg=environment(card)
                cfg.update(GAR182_REVISION=sha,GAR182_TRIAL_ROWS=str(width),GAR_BUDGET='4')
                rules=dest/f'control{card}.json'
                save(rules,dict(routes={str(k):str(dest/f'net{card}-channel{k}.jsonl')for k in (5,6,7,8)}))
                cmd=[setting('--pi05-python'),'-Bu',E/'eval142_policy.py','serve',O,rules,'--model-path',checkpoint,
                     '--rlinf-repo',setting('--pi05-rlinf-repo'),'--max-batch','16','--wait-ms','30','--port',port,
                     '--metrics',dest/f'setup{card}.jsonl']
                procs[port]=launch(False,cmd,cfg,dest/f'service{card}.log')
        while True:
            if any(pr.poll() is not None for pr in procs.values()):raise RuntimeError('Read service log')
            if time.monotonic()-start>480:raise TimeoutError('Serving')
            if all(ready(port)for port in procs):break
            time.sleep(2)
        for idx,(dest,checkpoint,sha) in enumerate(entries):
            save(dest/'model.json',dict(name=checkpoint.name,sha256=sha,width=width,retained=retained,
                 ports=[58200+10*idx+c for c in CARDS],seconds=time.monotonic()-start))
        yield procs
    finally:
        if pool is None:procs.release()
        for pr in procs.values():end(pr)
        procs.clear()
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
def wave(out,services,t,jobs,lanes,routes):
    folder=out/f"clients-{t}-{time.time_ns()}";folder.mkdir()
    save(folder/'work.json',dict(task=t,jobs=jobs,routes=routes,prime=out.name=='prime'))
    (folder/'next').write_text('0')
    procs={};pids={};start=time.time();errors=[]
    def client(c,i):
        k=f'{c}-{i}'
        pr,fresh=services.assign(c,k,folder,t)
        procs[k]=pr;pids.setdefault(k,[]).append(pr.pid);save(folder/'pids.json',pids)
        if fresh:time.sleep(.65)
    req=sum(len(chs)for _,chs in jobs)
    def count():
        return sum((Path(routes[idx]['out'])/str(t)/str(ch)/str(seed)/'result.json').is_file()
                   for seed,chs in jobs for idx,ch in chs)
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
def slow_first(jobs,history):
    """Order only outstanding work. Keep the bank, prompts and allowed conditions intact."""
    if not jobs or not history:return jobs
    steps={int(k):r['steps'] for k,r in history.items()}
    usual=statistics.median(steps.values())
    return sorted(jobs,key=lambda j:-len(j[1])*steps.get(j[0],usual))
def group(out,t,filters,services,lanes,rev,size=192,extras=(),same_model=False,history=None):
    """Run all settings on one seed before advancing. Each rollout resets the native world."""
    bank=read(D/'tasks'/TASKS[t]/'bank.json')
    assert len(set(bank['seeds']))==192 and digest(bank['by_seed'])==bank['sha256']
    seeds=bank['seeds'][:size]
    specs=[(out,rev,filters),*extras]
    if same_model:assert all(sha==rev for dst,sha,fs in specs)
    routes=[dict(out=str(dst),revision=sha,offset=0 if same_model else 10*i)for i,(dst,sha,_)in enumerate(specs)]
    total=size*sum(len(fs)for _,_,fs in specs)
    for k in range(7):
        todo=collections.defaultdict(list)
        for idx,(dst,sha,fs)in enumerate(specs):
            for seed,channels in receipts(dst,t,fs,seeds,sha,bank)[0]:
                todo[seed].extend((idx,ch)for ch in channels)
        if not todo:break
        if k==6:raise RuntimeError('Unfinished scene claims')
        if (A/'hold.eval').exists():raise RuntimeError('Paused')
        wave(out,services,t,slow_first(list(todo.items()),history),lanes,routes)
    resources=[json.loads(line)for d in out.glob(f'clients-{t}-*')if(d/'resources.jsonl').exists()
               for line in (d/'resources.jsonl').read_text().splitlines()]
    times=[read(p)for p in out.glob(f'clients-{t}-*/current.json')]
    reports=[]
    for dst,sha,fs in specs:
        left,results=receipts(dst,t,fs,seeds,sha,bank)
        assert not left and len(results)==len(fs)*size
        reports.append(profile(dst,t,fs,bank,results,size,resources,times,lanes,total))
    return reports if extras else reports[0]
def profile(out,t,filters,bank,results,size,resources,times,lanes,shared_total):
    total=len(results)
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
    wall=sum(r['elapsed']for r in times)
    peak=[max(r['gpu'][i][1]for r in resources)for i in range(2)]
    row=dict(task=t,conditions=summary,wall=wall,shared_total=shared_total,seconds192=wall*192/shared_total,total=total,peak_mib=peak,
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
    pool=Resident()
    try:
        with servers(out,path,rev,12,pool)as p:
            # Condition both timings on the same hot workers. Keep all cold-start cost visible.
            if mode=='bench':
                prime=out/'prime';prime.mkdir(exist_ok=True)
                group(prime,0,[5],p,24,rev,24)
            for t,chs,n in cases:
                for lanes in ([16,24]if mode=='bench'else[4]):
                    sub=out/f'lanes-{lanes}';sub.mkdir(exist_ok=True)
                    results.append(group(sub,t,chs,p,lanes,rev,n))
        if mode=='dry':
            # Re-open the same weights, after changing tasks four times, and compare all arrays.
            again=out/'reload'
            copies=[(again/str(i),path,rev) for i in [1,2]]
            with servers(again,path,rev,12,pool,copies)as p:
                group(again,0,[5,6,7,8],p,4,rev,2,[(d,s,[5])for d,_,s in copies])
            report=[]
            for original in (out/'lanes-4/0').glob('*/*/result.json'):
                a=read(original)
                b=read(again/original.relative_to(out/'lanes-4'))
                assert (a['success'],a['steps'],a['hashes'])==(b['success'],b['steps'],b['hashes'])
                report.append([a['seed'],a['channel']])
            assert len(report)==8
            for dest,_,sha in copies:
                for file in (dest/'0/5').glob('*/result.json'):
                    a,b=read(file),read(again/file.relative_to(dest))
                    assert (a['success'],a['steps'],a['hashes'])==(b['success'],b['steps'],b['hashes'])
                    report.append([a['seed'],a['channel'],int(dest.name)])
            assert len(report)==12
            # One worker/card measured here. Keep the spare for the largest scene and different grouping.
            trial_peak=max(read(again/'0/profile.json')['peak_mib'])
            one_peak=max(max(r['peak_mib'])for r in results)
            cost=max(4352,one_peak-12526)
            capacity=next((2*k for k in (8,6) if trial_peak+(k-1)*cost<76300),0)
            save(again/'verified.json',dict(pairs=report,retained=read(again/'model.json')['retained'],
                peak_mib=trial_peak,additional_mib=cost,lanes=capacity))
    finally:pool.release()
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
def summaries(mode):
    # Official results are already sealed. A plotting or reporting error must not hold up the next run.
    from split182 import score
    from pairscore182 import main as compare
    rows=score(mode)
    assert len(rows)==(30 if mode=='joint' else 6)
    assert all(v['scores']['all'][1]==192 for v in rows)
    compare(mode)
def schedule(mode):
    lanes=read(W/'eval-profile.json')['lanes']
    # A memory probe alone cannot replace the measured one-model schedule.
    proof=W/'compare182'/'verdict.json'
    if mode=='joint' and lanes==24 and proof.is_file():
        v=read(proof)
        if (v.get('identical')==288 and v.get('midpoint_matches')==48
            and v.get('selected')==16 and v['16']['elapsed']<v['24']['elapsed']
            and v['16']['waves']<v['24']['waves'] and v['16']['peak_mib']<76300):
            return lanes,16
    return lanes,0
def formal(mode):
    job=JOBS/('gar182-five' if mode=='joint'else 'gar182-drawer')
    last,best,ninety=read(job/'retention118.json')['evaluation']
    from budget182 import length,position90
    assert last==length(mode) and ninety==position90(mode) and len(set((last,best,ninety)))==3
    pairs=cpu_pairs(mode)
    basefolder=W/mode/'scores'
    lanes,multi=schedule(mode)
    steps=[(best,[5,6,7,8]),(last,[5]),(ninety,[5])]
    summary=[]
    pool=Resident()
    mid=W/'mid182/panel.json'
    prior=read(mid) if mid.is_file() else {}
    history=[prior.get(name,{}).get('reactive',{}) for name in TASKS]
    print('evaluation lanes',multi or lanes,'resident models',3 if multi else 1,flush=True)
    try:
        if multi:
            roots=[basefolder/str(step)for step,_ in steps]
            models=[job/'checkpoints'/f'global_step_{step}'for step,_ in steps]
            aliases=[revision(path)for path in models]
            assert len(set(aliases))==3
            entries=list(zip(roots,models,aliases))
            additional=[(r,s,[5]) for r,_,s in entries[1:]]
            with servers(*entries[0],12,pool,entries[1:])as services:
                for t in range(5 if mode=='joint' else 1):
                    reports=group(roots[0],t,steps[0][1],services,multi,aliases[0],192,additional,history=history[t])
                    for step,row in zip((s for s,_ in steps),reports):
                        summary.append(dict(ckpt=step,**row))
                    save(basefolder/'results.json',summary)
        else:
            for step,conditions in steps:
                path=job/'checkpoints'/f'global_step_{step}'
                root=basefolder/str(step);root.mkdir(exist_ok=True,parents=True)
                rev=revision(path)
                with servers(root,path,rev,12,pool)as services:
                    for t in range(5 if mode=='joint' else 1):
                        r=group(root,t,conditions,services,lanes,rev,history=history[t])
                        if len(conditions)>1:
                            history[t]={str(s):{'steps':read(root/str(t)/'5'/str(s)/'result.json')['steps']}
                                        for s in read(D/'tasks'/TASKS[t]/'bank.json')['seeds']}
                        summary.append(dict(ckpt=step,**r))
                        save(basefolder/'results.json',summary)
    finally:pool.release()
    idle()
    n=sum(q['total']for q in summary)
    assert n==(5760 if mode=='joint' else 1152)
    save(basefolder/'done.json',dict(at=time.time(),rollouts=n))
    note(basefolder,'scored',mode=mode,episodes=n)
    try:summaries(mode)
    except Exception:traceback.print_exc()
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
