"""Install 24-way scheduling for pending cohorts. Never rewrite the live evaluation, any seed or any model."""
from pathlib import Path
import sys,os,shutil,json,tempfile,subprocess,hashlib,time
from switch155 import W,G,D,S,B,M,OPS,read,write,monitor
A=G/'eval149'
X=G/'eval155ext'
def scheduled(root,cfg,execute):
    if execute and not getattr(scheduled,'started',False):
        monitor('ab-'+root.parent.name)
        scheduled.started=True
    old=read(G/'one-selection143/runtime-50000/plan.json')
    ref={e['budget']:Path(e['out']) for e in old['entries']}
    bank={seed:i%2 for i,l in enumerate(cfg['lanes']) for seed, in l}
    assert len(bank)==192
    width=read(W/'choice.json')['width']
    assert width==24
    cost={s:sum(max(15,min(400,read(ref[e['budget']]/f'seed-{s}/group141.json')['run'])) for e in cfg['entries'])for s in bank}
    work=[0.]*width
    lanes=[[]for _ in work]
    for seed in sorted(bank,key=lambda s:(-cost[s],s)):
        n=min((k for k in range(bank[seed],width,2) if len(lanes[k])<8),key=lambda k:(work[k],len(lanes[k]),k))
        lanes[n].append([seed]);work[n]+=cost[seed]
    assert all(len(l)==8 for l in lanes) and {s:i%2 for i,l in enumerate(lanes)for s, in l}==bank
    opt=dict(cfg,lanes=lanes)
    write(root/'plan.json',opt)
    print('balanced',root.name,len(lanes),len(cfg['entries']),flush=True)
    return opt

def guarded_copy(destination):
    from rules155 import change
    destination.mkdir(exist_ok=True)
    for src in D.iterdir():
        if src.is_file() and src.suffix in ('.py','.json','.npz'):shutil.copy2(src,destination/src.name)
    assert 'if len(rows)>8:' in (destination/'eval142_policy.py').read_text()
    a,b=destination/'reactive142.py',destination/'verify148.py'
    x,y=change(a.read_text(),b.read_text())
    for file,v in ((a,x),(b,y)):
        compile(v,str(file),'exec')
        write(file,v)
    shutil.copy2(M/'rules155.py',destination/'rules155.py')
def patch(p,prior,after):
    assert prior in p and p.count(prior)==1,prior
    return p.replace(prior,after)
def install():
    from run152 import PY,ENV,JOBS
    assert len(list((M/'rule-samples155').glob('*.json')))==21
    choice=read(W/'choice.json')
    assert choice['width']==24 and choice['results']['24']['cases']==96
    assert not (G/'handoff154/started.json').exists()
    guarded_copy(X)
    one=M/'evaluate154.py'
    two=A/'matrix142.py'
    three=M/'careful155.py'
    base=W/'future-originals';base.mkdir(exist_ok=True)
    for p in (one,two,three):
        if not (base/p.name).exists():shutil.copy2(p,base/p.name)
    src=(base/one.name).read_text()
    src=patch(src,"D=G/'eval152'","D=G/'eval155ext'")
    src=patch(src,"if not small and execute and (M/'lanes154.py').is_file():","if not small:")
    src=patch(src,"from lanes154 import balance","from switch155 import balance")
    src=patch(src,"    last,best,ninety=models","    if execute and not small:\n        from switch155 import monitor\n        monitor('extended')\n    last,best,ninety=models")
    src=patch(src,"            cfg=balance(root,cfg)","            cfg=balance(root,cfg)\n            assert [len(l) for l in cfg['lanes']]==[8]*24")
    raw=(base/two.name).read_text()
    ab=patch(raw,"            assert [len(l) for l in cfg['lanes']]==[24]*8","""            import sys
            sys.path.append(str(Path(__file__).resolve().parents[1]/'review146'))
            from future155 import scheduled
            cfg=scheduled(root,cfg,cmd!='plan')""")
    # Keep the high-CFG probe on its own channels, with the same two guards.
    import rules155
    ca=G/'eval155'
    for f in ['reactive142.py','verify148.py','rules155.py']:
        if f!='rules155.py' and not (base/f).exists():
            assert (ca/f).read_bytes()==(D/f).read_bytes()
            shutil.copy2(ca/f,base/f)
        shutil.copy2(X/f,ca/f)
    for f,s in [(one,src),(two,ab)]:compile(s,str(f),'exec')
    env=dict(ENV,CUDA_VISIBLE_DEVICES='')
    cmds=[[one,'plan'],[three,'plan']]
    with tempfile.TemporaryDirectory()as t:
        cmds.append([A/'eval142.py','plan','--ops',OPS,'--output',Path(t)/'ab',*[JOBS/'gar143-one/checkpoints'/f'global_step_{s}' for s in [50000,48000,45000]]])
        try:
            write(one,src);write(two,ab)
            for args in cmds:
                subprocess.run([PY,'-Bu',*args],cwd=B,env=env,check=True)
        except BaseException:
            for f in (one,two,ca/'verify148.py',ca/'reactive142.py'):shutil.copy2(base/f.name,f)
            raise
    record=dict(width=24,seeds_per_lane=8,per_card=12,style=19,careful=3,ab=[19,19],time=time.time(),
        source={str(f.relative_to(G)):hashlib.sha256(f.read_bytes()).hexdigest()for f in [one,two,three,X/'reactive142.py',X/'verify148.py',X/'rules155.py',ca/'scale155.py']})
    write(W/'future.json',record)
    print('READY future',flush=True)
if __name__=='__main__':install()
