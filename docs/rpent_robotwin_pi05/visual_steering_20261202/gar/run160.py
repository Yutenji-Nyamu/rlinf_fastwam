"""Switch at the active 78,500-step lease. Use verified RGB for timing, release both cards to the old job afterwards."""
from handoff158 import *
from gate157 import validate
from serve159 import choose
import inspect,signal
H=G/'handoff160'
def compare():
    from run152 import stage
    validate(read(H/'saved.json')['step'])
    assert read(J/'retention118.json')['latest']==read(H/'saved.json')['step']
    stage('batch160',step=read(H/'saved.json')['step'],inputs=128)
    idle()
    meta=read(H/'same-ready.json')
    assert len(meta['ids'])==128
    threading.Thread(target=watch,daemon=True).start()
    src=inspect.getsource(trial)
    start=src.index("    cpu=")
    end=src.index("    start=time.time()")
    src=src[:start]+"""    d=read(p/'images.json')
    assert d['inputs']==read(H/'same-ready.json')['inputs'] and d['images'] and d['batch']==w
"""+src[end:]
    src=src.replace("G/f'probe158-","G/f'probe160-")
    ns=dict(globals())
    exec(compile(src,'trial160','exec'),ns)
    rows=[]
    for w,l in [(32,12),(64,12),(64,6)]:
        print('trial160',w,l,time.ctime(),flush=True)
        try:
            r=ns['trial'](w,l)
            proof=read(G/f'probe160-{w}-{l}/passed143.json')
            r['changes']=proof['updates']
            r['conflict']=[x['cache']['conflicts']for x in proof['rows']]
            assert not any(r['conflict'])
        except Exception as e:
            traceback.print_exc()
            r=dict(ok=False,batch=w,layers=l,error=type(e).__name__)
        rows.append(r)
        print('measured160',r,flush=True)
        write(H/'measure.json',dict(trials=rows,time=time.time()))
        if (w==32 and not r['ok'])or(w==64 and r['ok']):break
    idle()
    decision=choose(rows)
    write(H/'decision.json',dict(time=time.time(),trials=rows,choice=decision,
        step=read(H/'saved.json')['step'],inputs=meta['inputs'],unique=meta['unique'],hist=meta['hist']))
    print('selected160',decision,flush=True)
def handover():
    # The caller holds owner.lock and will run the original resume157 after this one probe.
    assert read(H/'same-ready.json')['inputs']==read(G/'probe160-32-12/images.json')['inputs']
    assert not (H/'decision.json').exists()
    r=M/'resume157.py'
    original=(H/'resume157.before').read_text()
    assert r.read_text()==injected(original)
    write(r,original)
    try:compare()
    except BaseException:
        traceback.print_exc()
        write(H/'smoke-error.json',dict(time=time.time(),message=traceback.format_exc()[-1300:]))
        for _ in range(60):
            if (H/'release').is_file():break
            if (H/'retry').is_file():
                try:compare()
                except BaseException:traceback.print_exc()
                break
            time.sleep(2)
    finally:idle()
def injected(src):
    point="    W=M.parent/'handoff155'"
    assert src.count(point)==1
    return src.replace(point,"    from run160 import handover\n    handover()\n"+point)
def switch():
    from lane160 import live,send,step
    from gate157 import validate
    t=read(H/'saved.json')['step']
    validate(t)
    assert read(J/'retention118.json')['latest']==t and not (H/'resume.json').exists()
    for w,l in [(32,12),(64,12),(64,6)]:
        a=read(G/f'probe160-{w}-{l}/images.json')
        assert a['inputs']==read(H/'same-ready.json')['inputs'] and a['images']
    crews=live();items=sum(crews.values(),[])
    assert len(items)>0
    man,={int(Path('/proc',str(a[0]),'stat').read_text().split()[3])for a in items}
    root=int((M/'early160.py.pid').read_text())
    proc=Path('/proc',str(man))
    assert (G.parents[1]/'owner.lock') in {f.resolve() for f in Path('/proc',str(root),'fd').iterdir()}
    assert int((proc/'stat').read_text().split()[3])==root
    assert os.fsencode(M/'pilot160.py')in(proc/'cmdline').read_bytes().split(bytes(1))
    r=M/'resume157.py';src=r.read_text()
    if 'run160' in src:
        src=(H/'resume157.before').read_text()
        assert r.read_text()==injected(src)
    assert 'extension154.py'in src and 'resume152original154.py'in src and 'run160'not in src
    patch=injected(src)
    compile(patch,r.name,'exec')
    write(H/'resume157.before',src)
    write(H/'deferred.json',dict(step=t,at=time.time(),completed_before=len(list(D.glob('*/pass.json'))),
                   progress={q[2].stem:step(q)for q in items},remaining='original dense158 at the 80000 boundary'))
    write(r,patch)
    assert r.read_text()==patch
    # End only this optional prefetch. All committed episodes stay usable. No shared services are touched.
    os.kill(man,signal.SIGSTOP)
    try:
        liveitems=sum(live().values(),[])
        for q in liveitems:send(q,signal.SIGTERM)
        os.kill(man,signal.SIGTERM)
    finally:
        try:os.kill(man,signal.SIGCONT)
        except ProcessLookupError:pass
    print('deferred only the current prefetch',man,len(liveitems),t,flush=True)
if __name__=='__main__' and sys.argv[1]=='start':switch()
