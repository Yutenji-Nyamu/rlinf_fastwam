"""Two-card B64 fixed-input A/B/A with the resident 187 cache at a normal segment exit.
Only a successful comparison can write the optional existing ahead185 marker."""
from midwatch187 import *
import runner187 as tr
import numpy as np,shutil,statistics
J=T/'joint185'
src_root=HIST=T.parent/'pi185'/'ahead-src'
sys.path[:0]=[str(D),str(src_root)]
import paired185 as ab
import recheck186 as rc
ROOT=T/'feed187'
TRIAL=D.parent/'probe187-feed-ab'
REC=ROOT/'state.json'
PHASE=2
START=8500
STOP=12500
SHA='c46497f4edc50f0c00d5491b225d3b596b2667d3c7edeea6b70d6708565bcbfd'
def status(state,**fields):
    doc=dict(state=state,at=time.time(),pid=os.getpid(),**fields)
    save(REC,doc);print(doc,flush=True)
def active():
    assert owner() and read(Q)['cards']==[5,6] and not any(F.glob('hold.*')) and not (F/'pause').exists()
    assert not (D/'adopt185.json').exists()
    assert ab.digest(D/'ahead185.py')==SHA
    assert read(D/'active159.json')['part']==PHASE
    entry=read(J/f'active/64-{PHASE}/lease.json')
    assert entry['active'] and entry['lo']==START and entry['hi']==STOP
    assert read(CK/'recipe.json')['speed']=='original'
    assert not read(CK/'train143-0.json')['cache']['conflicts']
    return entry
def trialenv(cards):
    return dict((k,v.replace(str(D),str(TRIAL)))for k,v in tr.env(cards).items())
def replace(name,start,repl):
    p=TRIAL/name
    txt=ab.change(p.read_text(),start,repl)
    compile(txt,name,'exec')
    p.write_text(txt)
def prep():
    assert tr.plan()[PHASE:PHASE+2]==[START,STOP] and active()
    ROOT.mkdir(exist_ok=False)
    TRIAL.mkdir()
    for f,dig in read(D/'production.json')['code'].items():
        assert ab.digest(D/f)==dig and Path(f).name==f
        shutil.copyfile(D/f,TRIAL/f)
    # The exact same map, key digests, labels, sampler inputs and live memfd.
    # Shift only the pilot draw cursor to the first samples present in this lease.
    for f in J.iterdir():
        if f.name!='draws64.npy':(ROOT/f.name).symlink_to(f,target_is_directory=f.is_dir())
    draws=np.load(J/'draws64.npy',mmap_mode='r')
    assert len(draws)==8000000
    series=np.roll(draws,-64*START)
    assert np.array_equal(draws[START*64:(START+36)*64],series[:2304])
    assert min(np.load(J/f'active/64-{PHASE}/slots.npy')[series[:2304]])>=0
    np.save(ROOT/'draws64.npy',series)
    save(TRIAL/'active159.json',dict(part=PHASE,map=str(ROOT/f'active/64-{PHASE}/slots.npy')))
    for name,items in {
        'train142.py':[('max_steps=12\n','max_steps=36\n'),("r['step']==12","r['step']==36"),("==384 and","==1152 and"),("['batches']==24","['batches']==72"),("len(r['loss'])==12","len(r['loss'])==36"),("VisualSteeringSft187_joint_64_12","VisualSteeringSft187_feed_ab")],
        'train142_worker.py':[('max_steps==12:collect','max_steps==36:collect'),('self.step117<=12','self.step117<=36'),('        step=self.step117\n','        step=self.step117\n        self.stats142["pack_sec"]=getattr(self._prefix125.bank,"totals",[])\n')],
        'perf152.py':[('in (2,3,12):','in (2,3,36):'),('in (2,3):','in (2,3,36):')],
        'style_cache152.py':[('    def prepare(self,keys,stage):','''    def prepare(self,keys,stage):
        import time
        if not hasattr(self,'totals'):self.totals=[]
        start=time.perf_counter()
        result=self.raw_prepare(keys,stage)
        self.totals.append(time.perf_counter()-start)
        return result

    def raw_prepare(self,keys,stage):''')]
    }.items():
        for k,v in items:replace(name,k,v)
    rc.instrument(TRIAL)
    save(ROOT/'plan.json',{p.name:ab.digest(p) for p in TRIAL.iterdir() if p.is_file()})
    check()
def check():
    active()
    assert all(ab.digest(TRIAL/f)==k for f,k in read(ROOT/'plan.json').items())
    assert (TRIAL/'ahead185.py').read_bytes()==(D/'ahead185.py').read_bytes()
    assert curr()['phase']=='run'
    setup="import train142 as t; p,c=t.prepare('probe');assert c.runner.max_steps==36 and p.name=='probe152';from style_data152 import path;assert str(path())=="+repr(str(ROOT))+";print('DECK_OK',p.name,c.runner.max_steps,c.actor.global_batch_size)"
    subprocess.run([tr.PY,'-Bu','-c',setup],cwd=TRIAL,env=trialenv(''),check=True)
    status('checked')
def run_one(label,fg):
    tr.owner.idle()
    assert curr()==fg and active() and not (TRIAL/'passed143.json').exists()
    flag=TRIAL/'candidate185.json'
    if label=='candidate':save(flag,dict(approved=True,sha=SHA))
    if label=='repeat':flag.rename(TRIAL/'finished_candidate.json')
    assert flag.exists()==(label=='candidate')
    status('running',sample=label)
    t0=time.time()
    subprocess.run([tr.PY,'-Bu',TRIAL/'train142.py','probe'],cwd=tr.B,env=trialenv('5,6'),stdin=subprocess.DEVNULL,check=True)
    doc=read(TRIAL/'passed143.json')
    path=Path(doc['job'])
    assert TRIAL in path.parents
    (TRIAL/'passed143.json').rename(ROOT/(label+'.json'))
    data=ab.summarize(doc,label=='candidate')
    data['duration']=round(time.time()-t0,2)
    data['pack_ms']=[round(1000*statistics.median(r['pack_sec'][10:70]),3) for r in doc['rows']]
    data['loss_sha']=hashlib.sha256(json.dumps([q['loss']for q in doc['rows']]).encode()).hexdigest()
    data['inputs']=hashlib.sha256(json.dumps(rc.traces(doc)).encode()).hexdigest()
    save(ROOT/(label+'-receipt.json'),data)
    print('timing',label, data['mean'],data['median'],data['pack_ms'],data['gpu'],flush=True)
    return doc
def panel(fg):
    assert active()
    t0=time.time()
    results={k:run_one(k,fg)for k in ('baseline','candidate','repeat')}
    report=rc.gate(results,SHA)
    data={k:read(ROOT/(k+'-receipt.json')) for k in results}
    report.update(start=t0,wall=time.time()-t0,times=data)
    save(ROOT/'result.json',report)
    assert owner() and curr()==fg and active() and tr.plan()[PHASE+1]==STOP
    tr.owner.idle()
    if report['approved']:
        save(D/'adopt185.json',dict(approved=True,sha=SHA,experiment='pi187-feed-ab'))
    print('compared',report['approved'],[(x['equal'],x['input_matches'],x['gain'])for x in report['comparisons']],flush=True)
def trigger(fg,last):
    return fg.get('phase')=='run' and fg['name']=='pi187_train' and fg['part']==PHASE and fg['to']==STOP and last==STOP-500
def schedule():
    with (R/'feed187.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert read(REC)['state']=='checked' and not (ROOT/'result.json').exists()
        assert active() and curr()['phase']=='run'
        waiting()
        status('armed',cut=STOP)
        while not trigger(curr(),read(CK/'retention118.json')['latest']):
            assert read(CK/'retention118.json')['latest']<STOP
            time.sleep(6)
        def show(fg):
            vip=dict(fg,name='pi187_ab',phase='probe',at=STOP,time=time.time())
            save(F/'foreground.json',vip)
            save(Q,dict(read(Q),**vip,stage='gar182_pi187_ab'))
            panel(vip)
        try:
            exclusive_step(STOP,trigger,show,status,lambda:None)
        except BaseException:
            status('failed',error=traceback.format_exc()[-1100:])
            raise
        while curr().get('part')==PHASE:time.sleep(3)
        status('returned',enabled=(D/'adopt185.json').is_file())
        while read(CK/'retention118.json')['latest']<STOP+500:time.sleep(10)
        status('resumed_checkpoint',step=read(CK/'retention118.json')['latest'],enabled=(D/'adopt185.json').is_file())
if __name__=='__main__':
    assert __debug__
    if sys.argv[1:]==['prep']:prep()
    elif sys.argv[1:]==['check']:check()
    elif sys.argv[1:]==['arm']:schedule()
    else:raise ValueError(sys.argv)
