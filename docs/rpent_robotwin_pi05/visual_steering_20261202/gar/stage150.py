"""Test the two extra matrices, then append once at a natural handoff. No trainer changes."""
from pathlib import Path
import sys,os,time,subprocess,hashlib,tempfile
H=Path(__file__).resolve().parent
G=H.parent
B=G.parents[2]
sys.path.insert(0,str(B/'ops'))
from gar_priority117 import PY,ENV,STATE,read,save
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def raw_copy():
    src,dst=G/'eval148',G/'raw150eval'
    dst.mkdir(exist_ok=True)
    for f in src.iterdir():
        if f.suffix not in ('.py','.npz','.json'):continue
        data=f.read_bytes()
        if f.name=='eval142_policy.py':
            t=data.decode();key='        import gar_policy119 as policy'
            assert t.count(key)==1
            t=t.replace(key,key+'\n        from raw150 import adapt_raw\n        adapt_raw(policy)')
            compile(t,f.name,'exec');data=t.encode()
        x=dst/f.name
        if not x.exists():x.write_bytes(data)
        assert data==x.read_bytes()
    (dst/'raw150.py').write_bytes((H/'raw150.py').read_bytes())
    for k in ['eval142_planner.py','pose141.py','route140.py','eval142clock.npz']:
        assert sha(G/'eval143'/k)==sha(src/k)==sha(G/'eval149'/k)
    for k in ['eval142_policy.py','react_eval142.py','verify148.py','record142.py']:
        assert sha(src/k)==sha(G/'eval149'/k)

HOOK="""
    # Optional comparison only at the completed A -> B handoff.
    if sys.argv[1]=='select' and '--output' in sys.argv and Path(sys.argv[sys.argv.index('--output')+1]).resolve()==HERE.parent/'one-selection149a':
        import subprocess,traceback
        extra=HERE.parent/'review146'
        try:
            with (extra/'supplement150.log').open('ab')as f:
                rc=subprocess.run([sys.executable,'-Bu',extra/'insert150.py',str(os.getppid())],stdout=f,stderr=subprocess.STDOUT).returncode
            print('SUPPLEMENT150',rc,flush=True)
        except Exception:
            traceback.print_exc()
"""
def prepare(active):
    raw_copy()
    for which in ('fixed','expert'):
        subprocess.run([PY,'-Bu',H/'panel150.py','plan',which],env=ENV,cwd=B,check=True)
    f=G/'eval149/eval142.py'
    src=f.read_text()
    orig=(G/'eval148/eval142.py').read_text().replace(".name!='gar143-one'",".name not in ('gar149a-one','gar149b-one')")
    assert src==orig and src.rstrip().endswith("if __name__=='__main__':\n    main()")
    text=src.rstrip()+'\n'+HOOK
    compile(text,str(f),'exec')
    assert not any((G/('one-selection150'+k)).exists()for k in ['fixed','expert'])
    s=read(STATE/'queue.json')
    assert s['stage']in ('gar149_probe_a','gar149_train_a') and s['cards']==[5,6]
    assert b'gate149.py' in Path(f"/proc/{s['pid']}/cmdline").read_bytes()
    assert not (H/'panel150.json').exists()
    if active:
        assert read(STATE/'queue.json')==s and not f.is_symlink() and f.read_text()==src
        before=sha(f)
        tmp=f.with_suffix('.150.tmp')
        with tmp.open('x')as h:h.write(text)
        save(H/'panel150.json',dict(stage='queued',pid=s['pid'],updated=time.time(),after='eval_a',before='probe_b',
                old=before,appended=sha(tmp),fixed=[1,2,3,4],expert=[0,'reactive',4],groups=7,episodes=1344))
        tmp.replace(f)
        assert sha(f)==read(H/'panel150.json')['appended']
    print('PREPARED150',s['stage'],active,flush=True)
if __name__=='__main__':prepare(sys.argv[1]=='start')
