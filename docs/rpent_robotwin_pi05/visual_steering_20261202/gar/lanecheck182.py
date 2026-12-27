"""Compare scheduling only, on the two idle midpoint GPUs. No training or queue writes."""
from pathlib import Path
import os,sys,time,signal,subprocess,fcntl,json,tempfile,hashlib
from unittest.mock import patch
import eval182 as ev
import half182 as mid
from eval182 import read,save,W,A
from half182 import HOME,JOB,PANEL

ROOT=W/'compare182'
T=3
CONDITIONS=([5,6,7,8],[5],[5])

def check():
    import armhalf182,halfcheck182
    assert ev.CARDS==(5,6) and mid.precheck() and T in read(A/'branch-pass.json')['allow']
    src=armhalf182.generate((A/'rollout182.py').read_bytes())
    assert src==(A/'halfroll182.py').read_bytes()
    assert ev.schedule('single')==(24,0)
    for t in range(5):
        b=mid.bank(t)
        tasks=[(s,[(0,5)]) for s in b['seeds']]
        costs=read(HOME/'panel.json')[ev.TASKS[t]]['reactive']
        assert sorted(ev.slow_first(tasks,costs))==sorted(tasks)
    with tempfile.TemporaryDirectory(dir=ROOT)as tmp:
        halfcheck182.execute(Path(tmp))
        with patch.object(ev,'W',Path(tmp)):
            save(ev.W/'eval-profile.json',{'lanes':24})
            assert ev.schedule('joint')==(24,0)
            d=ev.W/'compare182';d.mkdir()
            v={'selected':16,'identical':288,'midpoint_matches':48,
               '16':dict(elapsed=10,waves=9,peak_mib=72000),'24':dict(elapsed=15,waves=13)}
            for key,val in [('identical',287),('midpoint_matches',47),('selected',24),('selected',16)]:
                save(d/'verdict.json',dict(v,**{key:val}))
                assert ev.schedule('joint')==(24,16 if key=='selected' and val==16 else 0)
            for key,val in [('elapsed',15),('waves',14),('peak_mib',78000)]:
                save(d/'verdict.json',{**v,'16':dict(v['16'],**{key:val})})
                assert ev.schedule('joint')==(24,0)
    print('preflight OK',ev.schedule('joint'),flush=True)

def same(a,b):
    return all(a[k]==b[k] for k in ('seed','task','text','scenes','checkpoint','channel','steps',
               'success','hashes','errors','calls')) and not a['errors']

def sample(root,i,ch,s):
    return read(root/'scores'/str(i)/str(T)/str(ch)/str(s)/'result.json')

def run(lanes,models):
    root=ROOT/str(lanes)
    entries=[(root/'scores'/str(i),path,sha)for i,(path,sha)in enumerate(models)]
    pool=ev.Resident()
    begin=time.monotonic()
    rows=[]
    costs=read(HOME/'panel.json')[ev.TASKS[T]]['reactive']
    try:
        if lanes==24:
            for params,channels in zip(entries,CONDITIONS):
                with ev.servers(*params,12,pool)as service:
                    rows.append(ev.group(params[0],T,channels,service,lanes,params[2],48,history=costs))
        else:
            extra=[(d,sha,[5])for d,_,sha in entries[1:]]
            with ev.servers(*entries[0],12,pool,entries[1:])as service:
                rows=ev.group(entries[0][0],T,CONDITIONS[0],service,lanes,entries[0][2],48,extra,history=costs)
    finally:pool.release()
    ev.idle()
    assert sum(r['total']for r in rows)==288
    rec=dict(elapsed=round(time.monotonic()-begin,2),waves=round(sum(r['wall']for r in rows[:1 if lanes==16 else 3]),2),
        peak_mib=max(max(r['peak_mib'])for r in rows),min_free_host=min(r['min_host']for r in rows),
        failures=sum(r['affected']for r in rows),success=[c['success']for r in rows for c in r['conditions']])
    save(root/'timing.json',rec)
    return rec

def check_paired(path,sha):
    # The original two 48-episode groups supply the independent reference.
    launch=ev.launch
    def derive(client,cmd,cfg,log):
        if client:cmd=[*cmd[:2],A/'halfroll182.py',*cmd[3:]]
        return launch(client,cmd,cfg,log)
    first=ROOT/'pair/scores';second=ROOT/'pair/autonomous'
    with patch.object(ev,'launch',derive),ev.servers(first,path,sha,12)as service:
        results=ev.group(first,T,[5],service,24,sha,48,[(second,sha,[5])],same_model=True)
    ev.idle()
    matches=0
    for s in PANEL[T]['seeds']:
        for dst,base in ((first,mid.REACT),(second,mid.AUT)):
            tail=Path(str(T))/'5'/str(s)
            a=read(dst/tail/'result.json');b=read(base/tail/'result.json')
            if dst==second:
                assert not(dst/tail/'reaction.jsonl').stat().st_size and 'carried' not in a
            matches+=int(same(a,b))
    original=sum(read(x/str(T)/'profile.json')['wall']for x in (mid.REACT,mid.AUT))
    save(ROOT/'paired-check.json',dict(matches=matches,separate=round(original,2),together=results[0]['wall']))
    assert matches==96

def bench():
    a=mid.CK
    b=JOB/'checkpoints/global_step_99500'
    # No third trained joint checkpoint at midpoint. The third independent service is a replica.
    models=[(x,ev.revision(x))for x in (a,b,HOME/'pinned'/a.name)]
    assert models[0][1]==models[2][1]!=models[1][1]
    assert not (ROOT/'24').exists() and not (ROOT/'16').exists()
    res={'task':ev.TASKS[T],'distinct_weights':2}
    with patch.object(ev,'Q',ROOT/'live.json'),mid.match(T,mid.OFFICIAL/ev.TASKS[T]/'bank.json'):
        for n in (24,16):res[str(n)]=run(n,models)
        res['identical']=sum(same(sample(ROOT/'24',i,c,s),sample(ROOT/'16',i,c,s))
            for i,chs in enumerate(CONDITIONS) for c in chs for s in PANEL[T]['seeds'])
        res['midpoint_matches']=sum(same(sample(ROOT/'24',0,5,s),
            read(mid.REACT/str(T)/'5'/str(s)/'result.json'))for s in PANEL[T]['seeds'])
        u,v=res['16'],res['24']
        res['selected']=16 if (res['identical']==288 and res['midpoint_matches']==48
            and not (u['failures'] or v['failures']) and u['elapsed']<v['elapsed']
            and u['waves']<v['waves'] and u['peak_mib']<76300)else 24
        save(ROOT/'verdict.json',res)
        print('compared',res,flush=True)
        check_paired(*models[0])

def open_slot():
    q=read(ev.Q)
    if not (q.get('mode')=='joint' and q.get('at')==100000 and q.get('part')==15
            and q.get('stage')=='gar182_prefill' and q.get('cards')==[5,6]):return False
    if any((HOME/f).exists() for f in ('result.json','returned.json','follow/done.json','follow/100000.json')):return False
    if any((A/f).exists()for f in ('hold.eval','hold.train','hold.pipeline')):return False
    if time.time()-read(HOME/'started.json')['time']>=read(HOME/'armed.json')['timeout_s']-180:return False
    args=Path('/proc',str(read(HOME/'session.json')['pid']),'cmdline')
    return args.exists() and os.fsencode(A/'half182.py') in args.read_bytes().split(b'\0')

def watch():
    with (ROOT/'once.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (ROOT/'start.json').exists():return
        check()
        while open_slot() and not (HOME/'paired.json').exists():time.sleep(5)
        if not open_slot():return
        ev.idle()
        if not open_slot():return
        assert read(JOB/'retention118.json')['latest']==100000 and (ev.D/'pause').exists()
        assert ev.base.resources()['free_data_GiB']>45
        start=time.time()
        p=subprocess.Popen([sys.executable,'-Bu',__file__,'bench'],cwd=A,start_new_session=True)
        try:
            save(ROOT/'start.json',dict(at=start,pid=p.pid))
            while p.poll() is None and open_slot():time.sleep(2)
        finally:
            if p.poll() is None:
                # Only our own isolated comparison group can be ended. Leave training and the panel untouched.
                for sig in (signal.SIGTERM,signal.SIGKILL):
                    try:os.killpg(p.pid,sig)
                    except ProcessLookupError:break
                    time.sleep(2)
            save(ROOT/'exit.json',dict(rc=p.wait(),at=time.time()))
if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    {'watch':watch,'check':check,'bench':bench}[sys.argv[1]]()
