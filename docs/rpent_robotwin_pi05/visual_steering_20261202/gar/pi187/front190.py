"""Extend the existing pi187 run. Transfer only the waiting controller after its normal 125k child has exited."""
from pathlib import Path
import sys,time,os,inspect,subprocess,shutil,traceback,fcntl,signal,contextlib,json
import midwatch187 as h
import deck190 as dk
from deck190 import T,R,X,E,U,tr,read,write,replace,verify
from runner187 import owner,job
A=h.F
def route(first):
    remaining=[r for r in h.schedules()[3:] if not r.startswith('hold ')]
    return (['pi187 B64 to 100000 (target 200000)',
         'pi187 100k panel 864 physical + follow48',
         'pi187 to 125000, pin full save, continue to 150000 at 2.5e-6',
         'pi187 150k panel 864 physical + follow48',
         'pi187 to 200000, keep 180000 and lowest distinct 500-step loss']+remaining)[first:]
def status(name,**fields):
    h.save(E/'dispatch.json',dict(state=name,at=time.time(),pid=os.getpid(),endpoint=200000,mid=[100000,150000],**fields))
def publish(i):
    rows=route(i)
    for f,k in [(A/'priority.json','schedule'),(T/'queued.json','order'),(h.Q,'order')]:
        z=read(f)
        z[k]=rows;z['target_updates']=200000
        if f==T/'queued.json':z.update(state=rows[0],plan='mid100+mid150+end200',pid=os.getpid())
        if f==h.Q:z['pid']=os.getpid()
        h.save(f,z)
def synchronize(i):
    items=route(i)
    if read(T/'queued.json')['order']==items:return
    prev=read(h.Q)['order']
    if read(T/'queued.json')['order']==prev==read(A/'priority.json')['schedule'] and h.owner():
        h.publish(items)
        h.save(T/'queued.json',dict(read(T/'queued.json'),target_updates=200000,plan='mid100+mid150+end200'))
def copy125():
    old=job/'checkpoints/global_step_125000'
    dst=E/'boundary125'
    if dst.exists():
        assert read(dst/'global_step_125000/size_complete.json')['step']==125000
        return
    work=E/'pin125.tmp';work.mkdir(exist_ok=True)
    assert old.is_dir() and tr.base.progress()==125000
    for n in ('recipe.json','retention118.json','checkpoint-loss-history.json'):
        shutil.copy2(job/n,work/n)
    assert shutil.disk_usage(E).free>38*2**30
    shutil.copytree(old,work/old.name,dirs_exist_ok=True)
    for f in old.rglob('*'):
        if f.is_file():
            peer=work/old.name/f.relative_to(old)
            assert peer.stat().st_size==f.stat().st_size
    assert read(work/old.name/'size_complete.json')['step']==125000
    work.rename(dst)
def apply_contract():
    assert read(E/'boundary125/retention118.json')['latest']==125000
    if read(job/'retention118.json')['latest']==125000:
        meta=read(E/'boundary125/retention118.json')
        losses=read(E/'boundary125/checkpoint-loss-history.json')
        low=min((int(x) for x in losses),key=lambda x:(losses[str(x)],x))
        assert (job/f'checkpoints/global_step_{low}/actor/model_state_dict/full_weights.pt').is_file()
        # train142.fixed checks the exact bytes, including two-space indentation.
        record=read(E/'continue-recipe.json')
        tmp=job/'recipe.continuing'
        tmp.write_text(json.dumps(record,indent=2))
        tmp.replace(job/'recipe.json')
        h.save(job/'retention118.json',dict(meta,evaluation=[200000,low,180000]))
    assert (job/'recipe.json').read_text()==json.dumps(read(E/'continue-recipe.json'),indent=2)
def stage(phase,part,at,stop,**extra):
    owner.stage('pi187_wait' if phase=='wait' else 'pi187_train',phase=phase,part=part,at=at,to=stop,batch=64,steps=200000,**extra)
    status('continuation',phase=phase,part=part,stop=stop)
def check_mid(n):
    root=T/f'mid{n}'
    if (root/'done.json').exists():
        rec=read(root/'done.json')
        assert rec['ck']==n*1000 and rec['physics']==864 and rec['follow_pairs']==48
        return True
    return False
def interlude(at):
    if at<125000:return
    for n in [100,150]:
        if at<n*1000 or check_mid(n):continue
        root=T/f'mid{n}'
        local=(root/'local-ready.json').exists()
        assert local or n==150 and at==150000
        if local:
            pulse=T.parent/'astra187/v2/round10pi/pc-pi'
            if not pulse.exists() or time.time()-pulse.stat().st_mtime>175:continue
        root.mkdir(exist_ok=True)
        publish(3 if n==150 else 1)
        owner.idle()
        owner.stage(f'pi187_mid{n}',phase='eval',at=at,steps=200000)
        status('midterm',step=n*1000,local_complete=local)
        with (root/'evaluation.log').open('ab') as out:
            subprocess.run([sys.executable,'-Bu',R/f'mid{n}.py','run'],cwd=R,stdout=out,stderr=out,check=True)
        owner.idle()
        assert check_mid(n) or (root/'local-ready.json').is_file()
        publish(4 if at>=150000 else 2)
def bind():
    base=tr.base
    sv=tr.savepoint
    sv.STEPS=200000;sv.KEEP=(200000,180000)
    sv._recover=sv._bind()
    base.D,base.J,base.P,base.job=X,U,T,job
    base.plan=verify;base.environment=lambda:dk.environment('5,6')
    base.stage=stage
    base.progress=lambda:sv._recover(job,'joint',X)
    src=inspect.getsource(base.train)
    src=replace(src,'assert progress()==125000','interlude(200000)\n    assert progress()==200000')
    src=replace(src,'steps=125000,windows=8000000','steps=200000,windows=12800000')
    src=replace(src,'if progress()>=hi:continue','if progress()>=hi:continue\n        interlude(lo)')
    scope=dict(vars(base),interlude=interlude)
    exec(compile(src,'B64-continuation','exec'),scope)
    base.train=scope['train']
    panel=tr.panel
    s=inspect.getsource(panel.candidates).replace('125000','200000').replace('112500','180000')
    exec(compile(s,'panel-200k','exec'),vars(panel))
def tests():
    v=verify()
    assert v[24]==100000 and v[30]==125000 and v[36]==150000 and v[-1]==200000
    assert tr.savepoint.budget182.length('joint')==200000 and Path(tr.base.PY)==Path(sys.executable)
    assert h.Q==owner.Q and job==h.CK and not any('hold X186' in z for z in route(0))
    assert [s for s in route(0) if '864' in s]==[route(0)[1],route(0)[3]]
    assert 'selected = [200000, other, 180000]' in (X/'storage159.py').read_text()
    def dry():
        import types,contextlib
        f=tr.base.train
        now=[125000];executed=[];inter=[];record=[]
        def run(mode):
            if mode=='run':
                now[0]=v[v.index(now[0])+1];executed.append(now[0])
            return 1.0
        class Lease:
            def __init__(self,folder):self.x=read(folder/'map.json')
            def __enter__(self):return dict(index=[self.x['slots']])
            def __exit__(self,*args):pass
        class Index:
            def __init__(self,n):self.n=n
            def read_bytes(self):return bytes([1])*self.n*33
        def mockread(p):
            if p.name.startswith('train143'):return dict(step=now[0],cache=dict(conflicts=0,error=0,warm_batches=0),allocated=1)
            if p.name=='retention118.json':return dict(evaluation=[200000,193500,180000])
            return read(p)
        mock=dict(f.__globals__,interlude=inter.append,run=run,stage=lambda *a,**k:None,read=mockread,
             Path=Index,plan=lambda:v,progress=lambda:now[0],maps174=types.SimpleNamespace(available=lambda:2048,lease=Lease),
             s=types.SimpleNamespace(stage=lambda *a,**kw:None),write=lambda p,d:record.append((p.name,d)),
             shutil=types.SimpleNamespace(disk_usage=lambda p:types.SimpleNamespace(free=10**15)))
        types.FunctionType(f.__code__,mock)()
        assert executed==v[31:] and inter==v[30:] and record[-1][1]['steps']==200000
        print('18 windows of training control, 150k before next fill, final=200000, no GPU',flush=True)
    bind();dry()
    # Check the exact rotation contract on an isolated sparse fixture. Never access a live writer.
    import tempfile,types
    with tempfile.TemporaryDirectory(dir=E)as td:
        root=Path(td); j=root/job.name; j.mkdir()
        base=root/'boundary125';base.mkdir()
        write(base/'retention118.json',dict(latest=125000,full=[125000],evaluation=[125000,124500,112500]))
        write(j/'retention118.json',read(base/'retention118.json'))
        write(base/'checkpoint-loss-history.json',{'124500':0.3,'125000':0.2})
        write(j/'checkpoint-loss-history.json',read(base/'checkpoint-loss-history.json'))
        write(root/'continue-recipe.json',read(E/'continue-recipe.json'))
        ck=j/'checkpoints/global_step_125000'
        ck.mkdir(parents=True)
        for key in ['size_complete','size_policy']:write(ck/(key+'.json'),dict(stage=j.name,step=125000))
        for file in ('model_state_dict/full_weights.pt','local_shard_checkpoint/checkpoint_rank_0.pt','local_shard_checkpoint/checkpoint_rank_1.pt'):
            f=ck/'actor'/file;f.parent.mkdir(exist_ok=True,parents=True)
            with f.open('wb')as fp:fp.truncate(1100000)
        fn=types.FunctionType(apply_contract.__code__,dict(globals(),E=root,job=j))
        fn();fn()
        assert tr.savepoint._recover(j,'joint',X)==125000
        print('restart and repeated transition metadata OK',flush=True)
def continue_full():
    with (R/'serial-front.lock').open('a+') as one,(A/'foreground.lock').open('a+')as fg:
        fcntl.flock(one,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(fg,fcntl.LOCK_EX|fcntl.LOCK_NB)
        owner.idle()
        assert not any(A.glob('hold.*')) and not (A/'pause').exists()
        (A/'run182.pid').write_text(str(os.getpid()))
        h.save(A/'foreground.json',dict(name='front187',pid=os.getpid(),time=time.time()))
        publish(2 if read(job/'retention118.json')['latest']<150000 else 4)
        owner.stage('pi187_prepare',resume=True,steps=200000)
        with owner.exclusive():
            apply_contract();bind()
            assert tr.base.progress()>=125000
            tr.base.train()
            publish(5)
            owner.stage('pi187_eval',checkpoints=tr.panel.candidates(),size=48)
            while True:
                try:
                    tr.panel.evaluate(48)
                    break
                except Exception as err:
                    if not owner.transient(1,str(err)):raise
                    owner.idle();time.sleep(30)
            result=read(tr.panel.OUT/'done48.json')
            assert result['rollouts']==1680
            for n in (2,3):
                publish(4+n)
                owner.stage('pi187_astra',selected=result['selected'] if n==2 else 180000,panel=n)
                subprocess.run([sys.executable,'-Bu',R/'suite187.py',str(n),str(result['selected'])],cwd=R,check=True)
                owner.idle()
            publish(9)
            owner.stage('pi187_complete',completed=True)
            status('complete',winner=result['selected'])
def previous_live(path,identity):
    # The parent can leave an exited process in /proc until it collects the exit code.
    try:
        if path.stat().st_ino!=identity:return False
        state=(path/'stat').read_text().rsplit(')',1)[1].split()[0]
        return state not in ('Z','X')
    except FileNotFoundError:
        return False

def transfer():
    # Existing controller has a fixed 125k loop in RAM. Release that wrapper only
    # after a clean final child exit, publication by both ranks and an independent full copy.
    fg=h.curr()
    assert fg['phase']=='run' and fg['part']==29 and fg['to']==125000
    z=h.waiting()
    assert h.owner() and h.waiting()==z and read(job/'retention118.json')['latest']==124500
    def notify(sig):
        if h.P.exists() and h.owner():os.kill(h.PID,sig)
        elif sig!=signal.SIGCONT:raise RuntimeError('foreground owner changed')
    rd,wr=os.pipe()
    guard=os.fork()
    if not guard:
        os.close(wr)
        try:os.read(rd,1)
        finally:
            try:notify(signal.SIGCONT)
            except ProcessLookupError:pass
            os._exit(0)
    os.close(rd)
    try:
        notify(signal.SIGSTOP)
        time.sleep(.25)
        assert h.owner() and (h.P/'stat').read_text().split()[2]=='T'
        status('wait_normal_125k_exit',child=int(z.name))
        while (z/'stat').read_text().split()[2]!='Z':time.sleep(3)
        assert int((z/'stat').read_text().split()[51])==0
        assert h.curr()==fg and tr.base.progress()==125000
        assert not any(A.glob('hold.*')) and not (A/'pause').exists()
        assert (T/'mid100/local-ready.json').is_file()
        rows=[read(job/f'train143-{i}.json')for i in (0,1)]
        assert all(r['step']==125000 and not r['cache']['conflicts'] and not r['cache']['error']for r in rows)
        owner.idle()
        copy125()
        verify()
        assert h.owner() and (h.P/'stat').read_text().split()[2]=='T'
        assert (h.P/'task'/str(h.PID)/'children').read_text().split()==[z.name]
        status('verified_125k_handoff',prior=h.PID)
        notify(signal.SIGTERM)
    finally:
        os.close(wr);os.waitpid(guard,0)
    while previous_live(h.P,h.INO):
        time.sleep(.25)
    # continue_full still requires both foreground locks, an idle card pair and the owner lease.
    h.save(T/'production/completed29.json',dict(at=fg['at'],stop=125000,prefill=fg['fill_s'],
        hits=[r['cache']['warm_batches']for r in rows],peak=[r['allocated']for r in rows],wall=round(time.time()-fg['time'],2)))
    continue_full()
def arm():
    verify()
    assert h.owner() and (h.P/'stat').read_text().split()[2]!='T'
    assert read(job/'retention118.json')['latest']<124500
    assert read(T/'mid100/dispatch.json')['state']=='armed'
    while h.owner():
        fg=h.curr()
        step=read(job/'retention118.json')['latest']
        i=2 if (T/'mid100/local-ready.json').exists()else 1 if fg.get('phase')=='eval'else 0
        if fg.get('name')=='pi187_mid100':synchronize(1)
        if fg.get('name')=='pi187_train':
            synchronize(i)
            if fg.get('part')==29 and fg.get('phase')=='run' and step==124500:return transfer()
        status('armed',saved=step,part=fg.get('part'),prior=h.PID,order=route(i))
        time.sleep(12)
if __name__=='__main__':
    assert __debug__
    tr.bind()
    if sys.argv[1:]==['check']:tests();sys.exit()
    with (E/'front.lock').open('a+')as once:
        fcntl.flock(once,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            if sys.argv[1:]==['arm']:arm()
            elif sys.argv[1:]==['resume'] and (E/'boundary125').is_dir():continue_full()
            else:raise ValueError('check, arm or resume after transition')
        except BaseException:
            status('attention',detail=traceback.format_exc()[-950:])
            raise
