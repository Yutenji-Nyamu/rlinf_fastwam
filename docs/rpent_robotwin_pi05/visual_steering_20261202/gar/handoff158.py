"""One handoff inside the existing GAR owner. Never signal the 80k job or launch a formal run."""
from pathlib import Path
import os,sys,subprocess,time,hashlib,json,statistics,threading,traceback,shutil
from switch155 import M,G,B,read,write,sample
from run152 import PY,ENV,JOBS,env,free_mib
D=M/'dense158'
F=M/'evaluate154.py'
BASE='a2d4ad965eb1a9827e822a7afb9aac9140c1b8006f8a9713b5fb460c1db54532'
ORIGINAL=D/'evaluate154.before'
ANCHOR="        run(G/'style-selection152'/'extension154',list(map(Path,sys.argv[2:])),True)"
ONCE="""        try:
            with (M/'dense158/handoff.log').open('a') as log:
                ret=subprocess.run([sys.executable,'-Bu',M/'handoff158.py','take'],cwd=B,stdout=log,stderr=subprocess.STDOUT)
                print('GAR 158 preflight exit',ret.returncode,flush=True)
        except Exception as exc:
            print('GAR 158 preflight unavailable',repr(exc),flush=True)
"""
J=JOBS/'gar154-one'
Q=G.parents[1]/'queue.json'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def inputs():
    files=[M/(s+'158.py')for s in ('plan','dense','probe','style_data','handoff')]
    files+=[D/'manifest.json',D/'plan.json']
    for w,l in ((32,12),(64,12),(64,6)):
        p=G/f'probe158-{w}-{l}'
        files.extend(p/(s+'.py') for s in ['train142','train142_worker','style_data152','gar_prefix130','gar_shared130','gar_cache124','gar_worker117'])
    return {str(f.relative_to(G)):sha(f)for f in files}
def chain(pid, scripts):
    ids=[]
    for script in scripts:
        proc=Path('/proc',str(pid))
        assert proc.stat().st_uid==os.getuid() and os.fsencode(script) in (proc/'cmdline').read_bytes().split(bytes(1))
        fields=(proc/'stat').read_text().split()
        ids.append((pid,int(fields[21])))
        pid=int(fields[3])
    assert Q.parent/'owner.lock' in {e.resolve()for e in (proc/'fd').iterdir()}
    return ids
def check(arm):
    q=read(Q)
    launch=max(J.glob('launches/*'))
    d=read(launch/'driver-identity.json')
    assert q['stage']=='gar152_extend154' and Path(q['directory'])==J and q['cards']==d['physical_gpus']==[5,6]
    seq=chain(d['pid'],[launch/'acceptance_driver.py',G/'train154/train142.py',M/'extension154.py',M/'resume157.py',M/'gate157.py'])
    assert d['start']==seq[0][1] and q['pid']==seq[2][0]
    assert q['target']==80000 and read(J/'retention118.json')['latest']<80000
    assert not (D/'started').exists()
    assert len(read(D/'plan.json'))==370 and read(M/'coverage158.json')['total']==114987
    assert read(M/'draw158.json')['lost']==0 and read(M/'draw158.json')['decision_hit']==6503
    assert len(read(M/'batchcheck158.json'))==2 and len(read(M/'cachetest158.json'))==2
    assert [r['batch'] for r in read(M/'probe158.json')]==[32,64,64]
    assert (M/'extension154.py').read_text().count("M/'evaluate154.py','run'")==1
    src=F.read_text()
    assert sha(F)==BASE and src.count(ANCHOR)==1 and "elif sys.argv[1]=='run':\n"+ANCHOR in src
    new=src.replace(ANCHOR,ONCE+ANCHOR)
    assert new.replace(ONCE,'')==src
    compile(new,F.name,'exec')
    from plan158 import commands
    import dense158
    assert 'hashlib' in vars(dense158)
    for r in read(D/'plan.json'):
        assert hashlib.sha256(commands(r).tobytes()).hexdigest()==r['control']
    import capture152 as c
    assert Path(c.AP).exists()
    assert shutil.disk_usage(D).free>(64+28)*2**30
    info=dict(time=time.time(),status='armed' if arm else 'checked',after=80000,previous=BASE,
              lanes=24,cards=[5,6],style=102,follow=268,frames=98648,
              hook=hashlib.sha256(new.encode()).hexdigest(),probes=[[32,12],[64,12]],
              fallback=[64,6],updates=12,formal=False,then='eval154',source=inputs())
    if arm:
        write(ORIGINAL,src)
        assert sha(ORIGINAL)==BASE and sha(F)==BASE
        write(M/'queue158.json',info)
        write(F,new)
        assert sha(F)==info['hook']
    else:write(D/'checked.json',info)
    print('preflight',info['status'],info['hook'],flush=True)
def idle():
    for _ in range(90):
        if min(free_mib(8))>=77500:return
        time.sleep(2)
    raise RuntimeError('not exclusively available')
def status(phase,**extra):
    rec=dict(time=time.time(),phase=phase,**extra)
    write(D/'handoff.json',rec)
    print(time.strftime('%F %T'),rec,flush=True)
def watch():
    with (D/'telemetry.jsonl').open('a')as log:
        while True:
            try:print(json.dumps(sample()),file=log,flush=True)
            except Exception:traceback.print_exc()
            time.sleep(2)
def stats(start):
    items=[json.loads(line)for line in (D/'telemetry.jsonl').read_text().splitlines() if line.endswith(']')]
    a=[r for r in items if r[0]>=start]
    return dict(samples=len(a),gpu_peak_mib=[max(r[c][0]for r in a)for c in [2,3]],ram_min_mib=min(r[1]for r in a))if a else dict(samples=0)
def trial(w,l):
    p=G/f'probe158-{w}-{l}'
    idle()
    status('short_test',batch=w,retained=l)
    cpu=dict(env(p),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    subprocess.run([PY,'-Bu',M/'probe158.py','images',str(w),str(l)],cwd=B,env=cpu,check=True,timeout=300)
    d=read(p/'images.json')
    assert d['inputs']==read(M/'probe158.json')[0]['inputs'] and d['images']
    start=time.time()
    subprocess.run([PY,'-Bu',p/'train142.py','probe'],cwd=B,env=dict(env(p),CUDA_VISIBLE_DEVICES='5,6'),check=True)
    assert (p/'passed143.json').stat().st_mtime>=start-1
    tested=read(p/'passed143.json')
    a,b=tested['rows']
    assert all(r['cache']['shared130']and r['cache']['warm_batches']>=12-128//w and r['follow']>0 for r in (a,b))
    steps=[max(x,y)for x,y in zip(a['step_seconds'],b['step_seconds'])]
    t=statistics.median(steps[5:11])
    return dict(ok=True,batch=w,layers=l,warm_s=t,samples_s=w/t,cold_step_s=steps[0],
                allocated_gib=[r['allocated']for r in (a,b)],reserved_gib=[r['reserved']for r in (a,b)],
                hits=[r['cache']['warm_batches']for r in (a,b)],updated=True,**stats(start))
def take():
    info=read(M/'queue158.json')
    assert sha(ORIGINAL)==BASE and sha(F)==info['hook']
    assert F.read_text().replace(ONCE,'')==ORIGINAL.read_text()
    write(F,ORIGINAL.read_text())
    assert sha(F)==BASE and info['source']==inputs()
    (D/'started').touch(exist_ok=False)
    q=read(Q)
    assert q['stage']=='gar152_eval154'and q['cards']==[5,6]and q['steps'][0]==80000
    cmd=Path('/proc',str(os.getppid()),'cmdline').read_bytes().split(bytes(1))
    assert os.fsencode(F)in cmd and b'run'in cmd
    chain(q['pid'],[M/'extension154.py',M/'resume157.py',M/'gate157.py'])
    assert read(J/'retention118.json')['latest']==80000
    assert read(max(J.glob('launches/*'))/'outcome.json')['cleanup_completed']
    from gate157 import validate
    validate(80000)
    idle()
    threading.Thread(target=watch,daemon=True).start()
    t=time.time()
    status('capture')
    subprocess.run([PY,'-Bu',M/'dense158.py','exclusive'],cwd=B,env=ENV,check=True)
    r=read(D/'capture.json')
    assert r['paired']==93 and r['rows']['ticks']==98648
    result=dict(capture_s=time.time()-t,capture=stats(t),trials=[],formal=False)
    write(M/'short158.json',result)
    for w,l in [(32,12),(64,12),(64,6)]:
        try:rec=trial(w,l)
        except Exception as exc:
            traceback.print_exc()
            rec=dict(ok=False,batch=w,layers=l,error=type(exc).__name__)
        result['trials'].append(rec)
        write(M/'short158.json',result)
        if (w==32 and not rec['ok']) or (w==64 and rec['ok']):break
    idle()
    ok=[r for r in result['trials']if r['ok']]
    if len(ok)==2:result['throughput_ratio']=ok[1]['samples_s']/ok[0]['samples_s']
    write(M/'short158.json',result)
    status('return_to_eval154',valid=len(ok))
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='take':
        try:take()
        except BaseException as exc:
            status('preflight_failed_return_to_eval154',error=type(exc).__name__)
            traceback.print_exc()
            sys.exit(1)
    else:
        assert sys.argv[1]in('check','start')
        check(sys.argv[1]=='start')
