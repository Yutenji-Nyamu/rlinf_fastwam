"""An optional second accelerator for feed187. A/B/C/A on a shared, populated 187 lease.
C is tested only after exact attention and backward agreement on both GPUs in A."""
from pathlib import Path
import os,sys,time,subprocess,json,hashlib,fcntl,signal,traceback
import feed187 as f
from feed187 import ROOT,TRIAL,D,T,R,CK,ab,rc,read,save,SHA
def swap(file,content):
    if file.suffix=='.py':compile(content,file.name,'exec')
    temp=file.with_name(file.name+'.new187')
    with temp.open('xb')as out:
        out.write(content);out.flush();os.fsync(out.fileno())
    temp.replace(file)
def short(original,n):
    code=ab.change(original.decode(),'mask = attention_mask if full else attention_mask[..., n:, :]',
                  f'mask = attention_mask[..., -{n}:, :] if full else attention_mask[..., n:, :]')
    return ab.change(code,'(0, 0, n, 0)',f'(0, 0, {n-160}, 0)').encode()
def prepare():
    assert f.active() and read(f.REC)['state'] in ('checked','armed')
    assert ab.digest(TRIAL/'gar_cache124.py')==ab.digest(D/'gar_cache124.py')
    assert not (TRIAL/'candidate185.json').exists()
    swap(TRIAL/'widthops187.py',(R/'widthops187.py').read_bytes())
    for n in [160,232,360,616,872]:compile(short((D/'gar_cache124.py').read_bytes(),n),'gar_cache124.py','exec')
    # No changes to the timed region. Capture one tensor set on step 36 and compare gradients afterwards.
    f.replace('train142_worker.py','        before=time.monotonic()','''        before=time.monotonic()
        if step==35 and (Path(__file__).parent/'capture-width').exists():
            import widthops187
            widthops187.enabled=True''')
    f.replace('train142_worker.py','        return r\n','''        if step==35 and (Path(__file__).parent/'capture-width').exists():
            try:widthops187.check(self.job117,self._rank)
            except Exception as error:print("width test",repr(error),flush=True)
        return r
''')
    f.replace('gar_cache124.py','        out = out[:, -length:].reshape(x.size(0), length, -1)','''        import widthops187
        if widthops187.enabled:
            widthops187.take(gemma.eager_attention_forward,ref,q,k,v,mask,out,ref.scaling)
        out = out[:, -length:].reshape(x.size(0), length, -1)''')
    save(ROOT/'plan-width.json',{p.name:ab.digest(p) for p in TRIAL.iterdir()if p.is_file()})
def compare(base,alt):
    x=ab.summarize(base,False);y=ab.summarize(alt,False)
    matched=sum(a==b for a,b in zip(rc.traces(base),rc.traces(alt)))
    equal=(x['checks']==y['checks'] and base['updates']==alt['updates'] and
        all(r[k]==s[k] for r,s in zip(base['rows'],alt['rows'])for k in ('loss','hist','trainable','aux185','channels152','follow')))
    gain=1-y['mean']/x['mean']
    return dict(equal=equal,gain=gain,input_matches=matched,approved=equal and matched==144 and gain>.015
        and y['median']<x['median'] and max(y['gpu'])<74)
def install(width):
    assert f.active() and f.tr.plan()[f.PHASE+1]==f.STOP
    code=D/'gar_cache124.py';manifest=D/'production.json';stamp=T/'verified.json'
    keep={z:z.read_bytes() for z in (code,manifest,stamp)}
    for p,b in keep.items():
        with (ROOT/('before-'+p.name)).open('xb')as file:file.write(b)
    replacement=short(keep[code],width)
    assert ab.digest(ROOT/'exact-short.py')==hashlib.sha256(replacement).hexdigest()
    assert read(CK/'retention118.json')['latest']==f.STOP
    try:
        plan=read(manifest);signed=read(stamp)
        assert plan['code'][code.name]==ab.digest(code) and signed['recipe']==ab.digest(manifest)
        swap(code,replacement)
        plan['code'][code.name]=ab.digest(code)
        save(manifest,plan);signed['recipe']=ab.digest(manifest);save(stamp,signed)
        f.tr.plan()
    except BaseException:
        for p,b in keep.items():swap(p,b)
        f.tr.plan()
        raise
def panel(fg):
    assert f.active() and all(ab.digest(TRIAL/k)==v for k,v in read(ROOT/'plan-width.json').items())
    start=time.time()
    marker=TRIAL/'capture-width'
    marker.touch(exist_ok=False)
    base=f.run_one('baseline',fg)
    marker.rename(ROOT/'captured')
    folder=Path(base['job'])
    tables=[read(p)for p in sorted(folder.glob('query-?.json'))]
    valid=[k for k in ('160','232','360','616','872') if len(tables)==2 and all(all(d[k]['equal']) for d in tables)]
    width=min(valid,key=lambda k:sum(d[k]['ms']for d in tables),default=None)
    save(ROOT/'shapes.json',dict(samples=tables,matched=valid,chosen=width))
    print('eligible',valid,'chosen',width,flush=True)
    candidate=f.run_one('candidate',fg)
    docs=dict(baseline=base,candidate=candidate)
    if width is not None:
        marker=TRIAL/'candidate185.json'
        marker.rename(ROOT/'off-for-query.json')
        code=TRIAL/'gar_cache124.py'; original=code.read_bytes()
        swap(ROOT/'exact-short.py',short((D/code.name).read_bytes(),int(width)))
        swap(code,short(original,int(width)))
        try:docs['query']=f.run_one('query',fg)
        finally:
            swap(code,original)
            (ROOT/'off-for-query.json').rename(marker)
    docs['repeat']=f.run_one('repeat',fg)
    tests=rc.gate(docs,SHA)
    candidates=['candidate']+(['query']if 'query'in docs else [])
    measures={k:read(ROOT/(k+'-receipt.json'))for k in docs}
    gate={k:[compare(docs[v],docs[k])for v in ('baseline','repeat')]for k in candidates}
    passed=[k for k in gate if all(x['approved']for x in gate[k]) and (k!='candidate'or tests['approved'])]
    winner=min(passed,key=lambda k:measures[k]['mean'],default='original')
    result=dict(approved=winner!='original',winner=winner,selected_width=int(width)if width else None,
                gate=gate,baseline_repeat=compare(base,docs['repeat']),start=start,wall=time.time()-start,times=measures)
    save(ROOT/'result.json',result)
    print('winner',winner,'tests',gate,flush=True)
    assert f.owner() and f.curr()==fg and f.active() and f.tr.plan()[f.PHASE+1]==f.STOP
    f.tr.owner.idle()
    if winner=='candidate':save(D/'adopt185.json',dict(approved=True,sha=SHA,experiment='pi187-feed-aba'))
    if winner=='query':install(int(width))
    save(ROOT/'decided.json',dict(applied=winner,checked=time.time(),config=ab.digest(D/'production.json')))
def check():
    assert f.active() and f.curr()['phase']=='run'
    assert all(ab.digest(TRIAL/k)==v for k,v in read(ROOT/'plan-width.json').items())
    assert not (TRIAL/'capture-width').exists()
    assert not (ROOT/'result.json').exists() and f.waiting()
    print('READY',read(CK/'retention118.json')['latest'],flush=True)
if __name__=='__main__':
    assert __debug__
    if sys.argv[1:]==['prepare']:prepare();check()
    elif sys.argv[1:]==['check']:check()
    elif sys.argv[1:]==['arm']:
        check()
        f.panel=panel
        f.schedule()
    else:raise ValueError(sys.argv)
