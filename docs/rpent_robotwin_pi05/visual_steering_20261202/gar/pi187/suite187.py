"""Serial pi evaluation after the production panel. One two-card pool, two disjoint ledgers."""
from lanes187 import *
import gc, traceback
import astra193 as astra
from unittest.mock import patch
from receipt187 import used
sys.path[:0]=[str(M/'five182'),str(M/'ms187')]
import half182 as mid
import styles187 as styles
from reviewlimit187 import budget, decision, feedback
from idle188 import idle as wait_for_both
w.idle=wait_for_both
RESIDENT_LANES=16
REQUEST_CAP=RESIDENT_LANES
SPOOL=V/'round10pi'
REVIEW_PROFILE=astra.PROFILE
def live_driver(extended=False):
    # Keep the same production exchange and request cap. No edits to existing result directories.
    sys.path.insert(0,str(R.parent/'work188'))
    if extended:
        from trial192 import install
        return install('production')
    from trial190 import driver
    driver()
    import review10driver
    return review10driver
FINAL=H/'pi187/final'
def manifest():
    bank=w.read(A/'bank.json')
    keys=[f"{i}-{seed}-pi" for i,row in enumerate(mid.PANEL) for seed in row['seeds']]
    assert len(keys)==len(set(keys))==240 and set(keys)=={f"{r['t']}-{r['seed']}-pi" for r in bank if r['policy']=='pi'}
    assert all((A/'packets'/k/'manifest.json').exists() for k in keys)
    return keys
def shortfollow(source):
    panel=w.read(R/'daily48.json')
    rows={r['name']:r for r in w.read(source)['rows']}
    group=[rows[k['name']]for k in panel['selected']]
    assert len(group)==48 and len(rows)==778
    return dict(digest=panel['digest'],hits_joint=sum(r['gain']>=.5 for r in group),rows=group)
def diagnose(n,ck,rev,out):
    normal=FINAL/'normal'/str(ck) if n==2 else styles.PI
    extra=FINAL/'styles'/str(ck) if n==2 else styles.DEST
    plain=FINAL/'autonomous'/str(ck) if n==2 else out/'autonomous'
    short=shortfollow((FINAL if n==2 else H/'joint')/f'follow/{ck}.json')
    score={}
    for ch in (5,6,7,8):
        block=[w.read((normal if ch==5 else extra)/str(t)/str(ch)/str(seed)/'result.json') for t in range(5) for seed in styles.bank(t)]
        assert len(block)==48 and all(v['checkpoint']==rev and v['complete'] and v['channel']==ch for v in block)
        score[str(ch)]=sum(int(v['success'])for v in block)
    pure=[]
    for t,p in enumerate(mid.PANEL):
        m,rows=w.receipts(plain,t,[5],p['seeds'],rev,mid.bank(t))
        assert not m and len(rows)==48 and all(len(v['events'])==len(v['calls'])==(v['steps']+159)//160 for v in rows)
        pure.append(sum(int(v['success'])for v in rows))
    from three187 import compare
    w.save(out/'paired-report.json',compare(out,plain,normal,mid.PANEL,rev))
    w.save(out/'diagnostics.json',dict(version=rev,autonomous=pure,styles=score,joint_follow=short))
def complete182(out,path,rev):
    assert rev==styles.expected['pi']
    plain=out/'autonomous'
    plain.mkdir(exist_ok=True)
    original=w.launch
    def create(client,cmd,cfg,log):
        if client:
            assert cmd[2]==M/'five182/rollout182.py'
            cmd=[*cmd[:2],M/'five182/halfroll182.py',*cmd[3:]]
        return original(client,cmd,cfg,log)
    with patch.object(w,'Q',out/'wave.json'),patch.object(w,'launch',create),w.servers(plain,path,rev,12)as pool:
        for t,p in enumerate(mid.PANEL):
            with mid.match(t,mid.OFFICIAL/p['task']/'bank.json'):
                w.group(plain,t,[5],pool,24,rev,48)
            assert all(not (plain/str(t)/'5'/str(seed)/'reaction.jsonl').stat().st_size for seed in p['seeds'])
    w.idle()
    styles.run()
    w.idle()
def server(c,path,rev,out):
    assert c in (5,6) and not w.ready(58200+c)
    cfg=w.environment(c)
    cfg.update(GAR182_REVISION=rev,GAR182_TRIAL_ROWS='12',GAR_BUDGET='4')
    rules=out/f'control{c}.json'
    w.save(rules,dict(routes={str(k):str(out/f'net{c}-channel{k}.jsonl')for k in (5,6,7,8)}))
    cmd=[w.setting('--pi05-python'),'-Bu',A/'pi_serve187.py','serve',w.O,rules,'--model-path',path,
         '--rlinf-repo',w.setting('--pi05-rlinf-repo'),'--max-batch','16','--wait-ms','30','--port',58200+c,
         '--metrics',out/f'setup{c}.jsonl']
    return w.launch(False,cmd,cfg,out/f'service{c}.log')
def resident(out,slot):
    from vulkan182 import init_sapien
    init_sapien(out)
    extended=astra.current(out)
    live=live_driver(extended)
    keys=w.read(out/'keys.json')
    for k in keys:
        d=out/k
        if (d/'result.json').exists():continue
        with (out/(k+'.lock')).open('a+') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if (d/'result.json').exists():continue
            if d.exists():d.rename(out/f'incomplete-{time.time_ns()}-{k}')
            d.mkdir()
            slot_info=dict(slot=slot,at=time.time(),gpu=5+slot%2)
            if extended:slot_info['review_version']=astra.REVIEW
            w.save(d/'slot.json',slot_info)
            live.run(k,SPOOL,limited=True)
            gc.collect()
def verify(rows,rev):
    cap=12 if rows[0]['protocol']=='budget12' else 10
    modern='asked' in rows[0]['history'][0]
    fallback='task-reobserve-v1' if modern else 'original-3x10'
    profile=rows[0]['history'][0].get('review_profile',fallback)
    for r in rows:
        assert r['protocol']=='budget'+str(cap) and r['revision']==rev and r['settle']==0
        hist=r['history']
        assert 1<=len(hist)==r['calls']<=cap and all(h.get('review_profile',fallback)==profile for h in hist)
        if modern:
            position=0
            for h in hist:
                assert 'asked' in h and h['start']==position
                position+=h.get('executed',0)
                for block in h.get('autonomous_tail',[]):
                    assert h is hist[-1] and len(hist)==cap and block['start']==position
                    assert 0<block['executed']<=160
                    position+=block['executed']
            assert position==r['steps']
        else:
            assert all('asked' not in h for h in hist)
            assert len({z['start']for z in hist})==(r['steps']+159)//160
        for j,z in enumerate(hist):
            b=z['budget']
            assert b['episode_max']==cap and b['episode_call']==j+1 and b['block_call']==z['version']<=3
            assert not j or (hist[j-1]['next']=='review_updated_plan')==(hist[j-1]['start']==z['start'])
        assert hist[-1]['next'] in ('budget','accept')
    from tokens187 import overview
    return dict(review_profile=profile,review_version=astra.REVIEW if profile==REVIEW_PROFILE else profile,
                autonomous_tail_episodes=sum(bool(r['history'][-1].get('autonomous_tail'))for r in rows),
                autonomous_tail_actions=sum(z['executed']for r in rows for z in r['history'][-1].get('autonomous_tail',[])),
                budget_audit=overview(rows),all=used(rows),by_task=[used([r for r in rows if r['t']==i])for i in range(5)],
                exhausted=sum(r['calls']==cap for r in rows),block_limit=sum(z['next']=='budget'for r in rows for z in r['history']))
class ReviewerOffline(Exception):
    """Keep every answer and completed result, then release both cards."""
def need_reviewer(out):
    if not launch.online(SPOOL,('pi',)):
        w.save(out/'standby.json',dict(at=time.time(),needs='pc-pi',pending=True))
        raise ReviewerOffline
def review(path,rev,out):
    if astra.current(out):astra.bind(out,w.save)
    keys=manifest()
    if not (out/'keys.json').exists():
        # Longest prior episodes first. Only the task and seed reach workers.
        refs=select()[0]
        keys.sort(key=lambda k:-w.read(refs[k]/'result.json')['steps'])
        w.save(out/'keys.json',keys)
    assert set(keys)==set(w.read(out/'keys.json'))
    def file(k):return out/k/'result.json'
    if all(file(k).exists() for k in keys):return verify([w.read(file(k))for k in keys],rev)
    SPOOL.mkdir(exist_ok=True)
    (SPOOL/'ready').touch()
    need_reviewer(out)
    main=[];workers=[];samples=[]
    t0=time.time()
    try:
        w.idle()
        for c in w.CARDS:main.append(server(c,path,rev,out))
        while not all(w.ready(58200+c)for c in w.CARDS):
            assert all(p.poll()is None for p in main) and time.time()-t0<900
            time.sleep(2)
        for attempt in range(3):
            todo=[k for k in keys if not file(k).exists()]
            if not todo:break
            for slot in range(min(RESIDENT_LANES,len(todo))):
                cfg=w.environment(5+slot%2)
                cfg.update(SIM_TWIN_TASK=w.TASKS[int(todo[slot][0])],X185_SOCKET='',
                    SOLVER_CACHE_VERIFIED=str(ev.M.parents[2]/'solver-cache-verified.json'),
                    ASTRA187_LEDGER='serial187/'+out.name,GAR187_EVAL_SHA=rev,GAR187_REVIEW='ten',ASTRA187_SETTLE='0')
                cfg['PYTHONPATH']+=os.pathsep+str(ev.M/'multi181')
                workers.append(w.launch(True,[w.AP,'-Bu',Path(__file__).resolve(),'client',out,slot],cfg,out/f'lane-{attempt}-{slot}.log'))
            while any(p.poll() is None for p in workers):
                assert all(p.poll()is None for p in main)
                if not all(file(k).exists() for k in todo):
                    need_reviewer(out)
                try:samples.append(dict(at=round(time.time()-t0,2),**memory()))
                except subprocess.TimeoutExpired:pass
                w.save(out/'watch.json',dict(active=[p.pid for p in workers if p.poll() is None],
                    start=t0,complete=sum(file(k).exists()for k in keys),samples=samples))
                time.sleep(4)
    finally:
        for p in workers+main:w.end(p)
    res=verify([w.read(file(k))for k in keys],rev)
    res.update(start=t0,end=time.time(),seconds=time.time()-t0,workers=RESIDENT_LANES,request_cap=REQUEST_CAP)
    return res
def audit():
    assert w.CARDS==(5,6) and w.schedule('joint')==(24,16)
    assert len(manifest())==240 and RESIDENT_LANES==16 and REQUEST_CAP==RESIDENT_LANES
    ck=w.JOBS/'gar182-five/checkpoints/global_step_180000'
    assert w.revision(ck)==styles.expected['pi']
    print('offline',shortfollow(H/'joint/follow/180000.json')['hits_joint'],[len(styles.bank(t))for t in range(5)])
    import review10driver, bounded187
    valid=set()
    for limit in (160,320,350,400,480,500,600,640,700,800,1000):
        left={0}
        for step in range(0,limit,160):
            after=set()
            for start in left:
                for v in range(1,2+budget(step,limit,start)['remaining_here']):
                    b=budget(step,limit,start+v-1,v)
                    assert b['remaining_total']>=b['reserved_future'] and str(b['episode_call']) in decision(b)
                    assert b['remaining_here']==budget(step,limit,start)['remaining_here']+1-v
                    after.add(start+v);valid.add(tuple(b.values()))
            left=after
        assert max(left)==min(10,(limit+159)//160*3)
    print('unique budget states',len(valid),'cases',len(manifest()),'controllers import OK')
def run_one(n,selected,local_only=False):
    assert n in (2,3) and w.CARDS==(5,6)
    done=w.read(FINAL/'done48.json')
    assert done['selected']==selected and done['rollouts']==1680
    ck=selected if n==2 else 180000
    path=w.JOBS/('gar187-five'if n==2 else'gar182-five')/'checkpoints'/f'global_step_{ck}'
    rev=w.revision(path)
    out=U/f'ten-{path.parents[1].name}-{ck}'
    out.mkdir(exist_ok=True)
    meta=out/'model187.json'
    if meta.exists():assert w.read(meta)['sha256']==rev
    w.save(meta,dict(sha256=rev,ck=ck,model=path.parents[1].name,review_profile=REVIEW_PROFILE,review_version=astra.REVIEW))
    if n==3:assert rev==styles.expected['pi']
    else:assert rev==w.read(FINAL/'normal'/str(ck)/'model.json')['sha256']
    if (out/'done.json').is_file():
        assert w.read(out/'done.json')['sha256']==rev and w.read(out/'done.json')['cohort']==240
        return True
    if local_only:
        assert n==3
        if not (out/'local-ready.json').is_file():
            complete182(out,path,rev)
            w.save(out/'local-ready.json',dict(sha256=rev,autonomous=240,extra_styles=144))
        assert w.read(out/'local-ready.json')['sha256']==rev
        return True
    if not (out/'usage.json').is_file():
        try:totals=review(path,rev,out)
        except ReviewerOffline:
            w.idle()
            return False
        w.save(out/'usage.json',totals)
        w.idle()
    if n==3:run_one(n,selected,local_only=True)
    diagnose(n,ck,rev,out)
    w.save(out/'done.json',dict(sha256=rev,protocol='budget12',review_profile=REVIEW_PROFILE,review_version=astra.REVIEW,cohort=240,report='usage.json',details='diagnostics.json'))
    (out/'standby.json').unlink(missing_ok=True)
    return True

def drain(n,selected,prior,once,wait):
    # The front controller owns both cards. Unattended work must precede any wait.
    if n==2:
        if prior():once(2,selected)
        return
    assert n==3
    while True:
        if prior() and once(2,selected) and once(3,selected):return
        once(3,selected,local_only=True)
        wait()

def execute(n,selected):
    import mid100,mid150
    def prior():
        for panel in (mid100,mid150):
            if panel.pending() and not panel.resume():return False
        return True
    def wait():
        w.save(FINAL/'offline187.json',dict(at=time.time(),local_complete=True,waiting='pc-pi'))
        while not launch.online(SPOOL,('pi',)):time.sleep(15)
    drain(n,selected,prior,run_one,wait)
    if n==3:
        (FINAL/'offline187.json').unlink(missing_ok=True)
        (SPOOL/'done').touch()
        # The native RPent baseline has a distinct PC spool. Never count these
        # calls as GAR reviews or overlap the two workloads.
        w.idle()
        native=H/'pi187/pure188'
        direct=V/'pure188'
        assert len(w.read(native/'panel.json'))==240 and direct!=SPOOL
        if not (native/'done.json').exists():
            from midwatch187 import F,Q,save,read
            stage=dict(read(F/'foreground.json'),name='pi188_native_astra',phase='eval',time=time.time())
            save(F/'foreground.json',stage)
            save(Q,dict(read(Q),**stage,stage='gar188_native_astra'))
            (native/'gate').write_text(str(os.getpid()))
            (direct/'ready').touch()
            subprocess.run([sys.executable,'-Bu',R.parent/'work188/native192.py','tail'],check=True)
        assert w.read(native/'done.json')['cases']==240
if __name__=='__main__':
    if sys.argv[1]=='check':audit()
    elif sys.argv[1]=='client':
        try:resident(Path(sys.argv[2]),int(sys.argv[3]))
        except BaseException:traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
        sys.stdout.flush();sys.stderr.flush();os._exit(0)
    else:execute(int(sys.argv[1]),int(sys.argv[2]))
