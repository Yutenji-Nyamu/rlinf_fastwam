"""Priority lane for the aligned 100k run followed by its two evaluations, then the paused baseline."""
import sys,os,subprocess,contextlib,time,traceback,shutil
from pathlib import Path
from unittest.mock import patch
from prepare170 import A,H,T,P,J,M,G,B,PY,ENV,read,write,digest,test
from handoff158 import Q,idle
from hold166 import memory,owner
from rescue166 import verified,memory_error
import serve159 as svc
import maps159
Z=G/'handoff163'
def log(phase,**kw):
    rec=dict(time=time.time(),stage='gar170_'+phase,pid=os.getpid(),cards=[5,6],task='put_object_cabinet',**kw)
    write(H/'running.json',rec);write(Q,rec)
    with (H/'history.jsonl').open('a')as f:print(__import__('json').dumps(rec),file=f)
    print(time.ctime(),rec,flush=True)
def confirm():
    proof=read(H/'preflight.json')
    assert proof['test']['optim_steps']==100000 and proof['images']['n']==96
    assert all(digest(G/name)==value for name,value in proof['sources'].items())
    assert digest(T/'style_data152.py')==digest(P/'style_data152.py')
    for k in range(3):
        d=H/'active'/f'32-{k}'
        assert read(d/'map.json')['sha']==digest(d/'slots.npy') and read(d/'map.json')['gib']<570
    assert shutil.disk_usage(J.parent).free>65*2**30
def training(new):
    # Same production probe, cache warmup, full saves, validation and optimizer path.
    lease=maps159.lease
    @contextlib.contextmanager
    def guarded(folder):
        need=read(folder/'map.json')['gib']+96
        while memory()['MemAvailable']<need:time.sleep(5)
        with lease(folder) as live:yield live
    with contextlib.ExitStack() as c:
        if new:
            confirm()
            shutil.copyfile(P/'style_data152.py',H/'style_data159.py')
            shutil.copyfile(M/'short158.json',H/'short158.json')
            c.enter_context(patch.multiple(svc,W=H,J=J,O=H/'style-selection159',directory=lambda w,l:T,
                trial=lambda h,args:test(args[0]),mark=log,M=H))
        c.enter_context(patch.object(maps159,'lease',guarded))
        if svc.endstep()<100000:svc.train(32,12)
        return svc.paths()
def run_eval(new,models):
    w=H if new else svc.W
    dest=H/'style-selection159' if new else svc.O
    steps=[int(p.name[12:]) for p in models]
    assert steps[0]==100000 and steps[-1]==90000 and len(set(steps))==3
    evalscript='eval170.py' if new else 'eval159.py'
    cpu='reply170.py' if new else 'reply159.py'
    status=log if new else svc.mark
    status('evaluate',steps=steps,groups=19,episodes=3648,follow=93,lanes=24)
    with patch.object(svc,'W',w): proc=svc.background(cpu,['score',*models])
    if not (dest/'overall.json').exists():
        subprocess.run([PY,'-Bu',M/evalscript,'run',*models],cwd=B,env=dict(ENV,CUDA_VISIBLE_DEVICES='5,6'),check=True)
    assert read(dest/'overall.json')['episodes']==3648
    if proc.wait()!=0:
        with patch.object(svc,'W',w):proc=svc.background(cpu,['score',*models])
        assert proc.wait()==0
    assert all(read(w/f'{p.parents[1].name}-{p.name}-follow.json')['groups']==93 for p in models)
    write(w/'finished.json',dict(time=time.time(),episodes=3648,follow_cpu_exit=0,selection=steps,output=str(dest)))
def run(new):
    for attempt in range(2):
        try:
            models=training(new)
            break
        except Exception:
            msg=traceback.format_exc()
            root=J if new else svc.J
            files=sorted(root.glob('launches/*/driver.log'))
            if files:
                with files[-1].open('rb')as f:
                    f.seek(max(0,files[-1].stat().st_size-180000))
                    msg+='\n'+f.read().decode(errors='replace')
            if attempt or not memory_error(msg):raise
            idle()
            if (root/'retention118.json').exists():verified(root)
            write(H/('retry170.json'if new else 'retry159.json'),dict(time=time.time(),detail=msg[-1040:]))
    run_eval(new,models)
def main():
    saved=read(H/'saved.json');parent=Path('/proc',str(os.getppid()))
    assert os.fsencode(M/'reB163.py')in (parent/'cmdline').read_bytes().split(bytes(1))
    assert int((parent/'stat').read_text().split(') ',1)[1].split()[1])==saved['controller']
    assert owner(saved['controller'])and Q.parent/'owner.lock' in {f.resolve()for f in Path('/proc',str(saved['controller']),'fd').iterdir()}
    before=read(Q)
    assert before['stage']=='gar152_train_b' and before['pid']==saved['controller']
    assert read(Path(saved['path'])/'outcome.json')['cleanup_completed']
    assert verified(svc.J)==saved['step'] and not J.exists()
    idle()
    with (H/'claimed').open('x')as f:print(time.time(),file=f)
    try:
        for new in [True,False]:
            name='170'if new else'159'
            try:
                idle()
                run(new)
                if not new:write(Z/'159-done.json',dict(time=time.time(),resumed_from=saved['step']))
            except Exception:
                write(H/(name+'-error.json'),dict(time=time.time(),error=traceback.format_exc()[-2300:]))
                traceback.print_exc()
    finally:
        idle()
        if read(Q).get('pid')==os.getpid():write(Q,dict(before,time=time.time()))
if __name__=='__main__':
    if sys.argv[1]=='run':main()
    elif sys.argv[1]=='test':confirm()
