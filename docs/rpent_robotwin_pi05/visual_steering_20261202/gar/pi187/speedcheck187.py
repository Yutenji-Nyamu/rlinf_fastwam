"""Measure a single 16-worker resident pool on the original 24 scenes between clean training jobs."""
from midwatch187 import *
from unittest.mock import patch
BASELINE='lanes10resident'
LABEL='lanes16parts'
RECEIPT=R/'profile16.json'
def client(manifest):
    import pool187 as p
    import statistics
    from collections import defaultdict
    work=Path(manifest).parent
    info=read(Path(manifest))
    assert info['mode']=='replay' and work.name==LABEL
    sys.path[:0]=[str(F),str(p.M/'xlong186/evalext')]
    import vulkan182
    t0=time.monotonic()
    vulkan182.init_sapien(work)
    t1=time.monotonic()
    import onepass187,rollout182 as rt
    times=defaultdict(list)
    def timed(name,fn):
        def run(*a,**kw):
            start=time.monotonic()
            try:return fn(*a,**kw)
            finally:times[name].append(round(time.monotonic()-start,5))
        return run
    for name in ('scene','make','camera_frame','pack','close'):
        setattr(rt,name,timed(name,getattr(rt,name)))
    def tick(key,spool):
        times.clear()
        t=time.monotonic()
        try:return raw(key,spool)
        finally:
            save(work/key/'clock.json',dict(process_init=t1-t0,from_init=t-t1,wall=time.monotonic()-t,spans=dict(times)))
    raw=onepass187.run
    with patch.object(onepass187,'run',tick),patch.object(vulkan182,'init_sapien',lambda d:None):
        p.resident(manifest)
def bench():
    import suite187 as suite,pool187 as p,statistics as stats
    w=suite.w;w.idle()
    ck=w.JOBS/'gar182-five/checkpoints/global_step_180000'
    rev=suite.styles.expected['pi']
    assert w.revision(ck)==rev and w.CARDS==(5,6)
    out=p.U/'benchmark16'
    out.mkdir()
    keys=read(p.U/'test-keys.json')
    assert len(keys)==24 and not (p.U/LABEL).exists()
    old=p.U/BASELINE
    assert set(keys)=={f.parent.name for f in old.glob('*-pi/result.json')}
    run=[];real=w.launch
    def record(flag,cmd,cfg,log):
        if flag:
            assert Path(cmd[2]).name=='pool187.py'
            cmd=[*cmd[:2],Path(__file__),*cmd[3:]]
        r=real(flag,cmd,cfg,log)
        run.append(r);return r
    deadline=time.monotonic()+1150
    def alarm(*a):raise TimeoutError('benchmark wall')
    signal.signal(signal.SIGALRM,alarm)
    signal.alarm(1150)
    try:
        with patch.object(w,'launch',record):
            for c in w.CARDS:suite.server(c,ck,rev,out)
            while not all(w.ready(58200+c)for c in w.CARDS):
                assert all(pr.poll() is None for pr in run) and time.monotonic()<deadline
                time.sleep(1)
            r=p.run_batch(LABEL,keys,16)
    finally:
        signal.alarm(0)
        for task in reversed(run):w.end(task)
    w.idle()
    assert r['exact']==r['scores']==r['inputs']==r['finished']==24
    details={}
    for kind in ('cold','warm'):
        rows=[read(p.U/LABEL/k/'clock.json')for i,k in enumerate(keys) if (i<16)==(kind=='cold')]
        details[kind]={f:stats.median(d['spans'][f][0]for d in rows)for f in ('scene','make','camera_frame','pack','close')}
    prior=read(old/'totals.json')
    save(R/'performance16.json',dict(old=prior,new=r,detail=details,delta_seconds=r['wall']-prior['wall']))
def boundary16(fg,done):
    return (fg['name']=='pi187_train' and fg['phase']=='run' and fg['part']==1 and
      fg['to']==8500 and fg['at']<=8000 and done==8000)
def notify(name,**k):
    save(RECEIPT,dict(state=name,time=time.time(),pid=os.getpid(),owner=PID,**k))
def panel(fg):
    stage=dict(fg,name='pi187_speed16',phase='eval',at=8500,time=time.time())
    save(F/'foreground.json',stage)
    save(Q,dict(read(Q),**stage,stage='gar182_pi187_speed16'))
    notify('measuring16')
    bench()
    notify('comparison_complete')
def schedule(apply):
    import suite187 as suite,pool187 as p
    assert read(T/'joint185/draws64.json')['edges'][:3]==[0,4000,8500]
    assert read(MID/'dispatch.json')['state']=='armed'
    assert read(Q)['order']==read(F/'priority.json')['schedule']==read(T/'queued.json')['order']==schedules()
    fg=curr()
    assert boundary16(fg,8000) and not boundary16(fg,7500) and not boundary16(dict(fg,part=2),8000)
    assert (R/'pool187.py').exists() and suite.w is p.w
    assert not (p.U/LABEL).exists() and not (p.U/'benchmark16').exists()
    ref=p.select()[0];keys=read(p.U/'test-keys.json')
    ds=[read(ref[k]/'result.json')for k in keys]
    assert len(keys)==len(set(keys))==24
    for k,d in zip(keys,ds):
        assert d['revision']==suite.styles.expected['pi']
        for h in d['history']:
            assert (p.V/'spool'/(k+'.'+h['input']+'.answer')).is_file()
    print('verified',len(ds),sum(d['calls']for d in ds),fg['to'],waiting(),flush=True)
    if not apply:return
    with (R/'profile16.lock').open('a+')as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        publish(['pi187 train through 8500','pi182 fixed responses 16 resident on 24 scenes']+schedules())
        while True:
            fg=curr();done=read(CK/'retention118.json')['latest']
            if done>=8500:
                notify('missed',saved=done)
                publish(schedules())
                return
            if boundary16(fg,done):break
            notify('armed',saved=done)
            time.sleep(12)
        try:exclusive_step(8500,boundary16,panel,notify,lambda:publish(schedules()))
        except Exception:
            notify('failed_check',detail=traceback.format_exc()[-800:])
            raise
        while curr().get('part',1)==1:time.sleep(6)
        notify('returned_to_train',phase=curr()['phase'])
        while read(CK/'retention118.json')['latest']<9000:time.sleep(12)
        notify('resumed_save',saved=read(CK/'retention118.json')['latest'])
if __name__=='__main__':
    if sys.argv[1]=='client':
        try:client(sys.argv[2])
        except BaseException:traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
        sys.stdout.flush();sys.stderr.flush();os._exit(0)
    else:
        assert sys.argv[1:]in (['check'],['arm'])
        schedule(sys.argv[1]=='arm')
