"""Use the same 12.5k lease for a joint trial, only if both changes pass separately.
Only the private, idle probe launcher is held. A pipe guard returns it on exit.
The regular handoff retains sole control of train and of which single winner is active."""
from abwidth187 import f,ab,rc,read,save,R,D,T,ROOT,TRIAL,SHA,compare,short
from pathlib import Path
import os,sys,signal,fcntl,time,shutil,json
OUT=ROOT/'together'
TEST=TRIAL.with_name('probe187-feed-joint')
dispatch=Path('/proc/1339532')
def ours():
    return (dispatch.exists() and dispatch.stat().st_uid==os.getuid() and dispatch.stat().st_ino==2052605846
        and (dispatch/'cmdline').read_bytes().split(b'\0')[-3:-1]==[os.fsencode(R/'abwidth187.py'),b'arm'])
def notify(phase,**args):
    line=dict(phase=phase,at=time.time(),**args)
    print(line,flush=True)
    save(OUT/'phase.json',line)
def alive():
    assert ours() and f.active() and f.curr()['name']=='pi187_ab'
    assert read(f.CK/'retention118.json')['latest']==12500
    assert read(ROOT/'state.json')['sample']=='repeat'
def child():
    ids=(dispatch/'task'/dispatch.name/'children').read_text().split()
    for item in ids:
        p=Path('/proc')/item
        if p.is_dir() and (p/'cmdline').read_bytes().split(b'\0')[-3:-1]==[os.fsencode(TRIAL/'train142.py'),b'probe']:
            assert p.stat().st_uid==os.getuid()
            return p
def release():
    if ours() and (dispatch/'stat').read_text().split()[2]=='T':
        os.kill(int(dispatch.name),signal.SIGCONT)
def check():
    assert ours() and f.active()
    assert read(ROOT/'shapes.json')['chosen']=='232'
    assert (ROOT/'candidate-receipt.json').is_file() and (ROOT/'exact-short.py').is_file()
    assert short((D/'gar_cache124.py').read_bytes(),232)==(ROOT/'exact-short.py').read_bytes()
    assert not TEST.exists() and not OUT.exists() and not (ROOT/'repeat.json').exists()
    assert compare(read(ROOT/'baseline.json'),read(ROOT/'candidate.json'))['approved']
def panel():
    alive()
    base,again,b,c=[read(path)for path in (ROOT/'baseline.json',TRIAL/'passed143.json',ROOT/'candidate.json',ROOT/'query.json')]
    eligible={k:[compare(a,v)for a in (base,again)]for k,v in [('candidate',b),('query',c)]}
    if not all(pair['approved']for pairs in eligible.values()for pair in pairs):
        notify('separate_gates_not_met',evidence=eligible);return
    if ab.summarize(c,False)['mean']>=ab.summarize(b,True)['mean']:
        notify('query_not_first');return
    assert rc.gate(dict(baseline=base,repeat=again,candidate=b),SHA)['approved']
    TEST.mkdir()
    for k,digest in read(ROOT/'plan-width.json').items():
        assert ab.digest(TRIAL/k)==digest
        content=(TRIAL/k).read_bytes()
        if k=='gar_cache124.py':content=short(content,232)
        (TEST/k).write_bytes(content)
    assert not (TEST/'capture-width').exists()
    assert not (TEST/'candidate185.json').exists()
    assert ab.digest(TEST/'ahead185.py')==SHA
    fg=f.curr()
    f.TRIAL=TEST;f.ROOT=OUT;f.REC=OUT/'state.json'
    notify('testing')
    doc=f.run_one('candidate',fg)
    comparisons={k:compare(v,doc)for k,v in [('baseline',base),('repeat',again),('query',c),('candidate',b)]}
    data=read(OUT/'candidate-receipt.json')
    approved=all(z['approved'] for z in comparisons.values()) and rc.gate(dict(baseline=base,repeat=again,candidate=doc),SHA)['approved']
    save(OUT/'result.json',dict(approved=approved,gate=comparisons,metrics=data))
    notify('tested',approved=approved,seconds=data['mean'])
def run():
    check()
    OUT.mkdir()
    notify('waiting')
    until=time.time()+360
    while time.time()<until and ours():
        doc=read(ROOT/'state.json')
        if doc['state']!='running':return notify('skipped',why=doc['state'])
        if doc.get('sample')=='repeat' and (dispatch/'wchan').read_text().strip()=='do_wait':
            z=child()
            if z is not None:break
        time.sleep(2)
    else:return notify('skipped',why='no_repeat')
    alive()
    rd,wr=os.pipe()
    guard=os.fork()
    if guard==0:
        os.close(wr)
        try:os.read(rd,1)
        finally:
            try:release()
            finally:os._exit(0)
    os.close(rd)
    try:
        assert ours() and child()==z and (dispatch/'wchan').read_text().strip()=='do_wait'
        os.kill(int(dispatch.name),signal.SIGSTOP)
        time.sleep(.2)
        assert ours() and (dispatch/'stat').read_text().split()[2]=='T'
        notify('waiting_for_repeat')
        while (z/'stat').read_text().split()[2]!='Z':time.sleep(2)
        assert int((z/'stat').read_text().split()[51])==0
        panel()
    finally:
        release();os.close(wr);os.waitpid(guard,0)
    if not (OUT/'result.json').is_file() or not read(OUT/'result.json')['approved']:return
    for _ in range(180):
        if (ROOT/'decided.json').exists():break
        time.sleep(1)
    else:return notify('skipped',why='no_selection')
    if read(ROOT/'decided.json')['applied']!='query':return notify('skipped',why='single_change_selected')
    assert f.owner() and read(f.CK/'retention118.json')['latest']==12500
    assert ab.digest(D/'gar_cache124.py')==ab.digest(ROOT/'exact-short.py')
    assert ab.digest(D/'ahead185.py')==SHA and not (D/'adopt185.json').exists()
    assert f.tr.plan()[3]==12500 and f.curr()['phase'] in ('probe','run','fill','wait')
    save(D/'adopt185.json',dict(approved=True,sha=SHA,experiment='pi187-joint-trial'))
    notify('both_installed',width=232)
if __name__=='__main__':
    assert __debug__
    if sys.argv[1:]==['check']:check()
    else:
        assert sys.argv[1:]==['arm']
        with (R/'together187.lock').open('a+')as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run()
