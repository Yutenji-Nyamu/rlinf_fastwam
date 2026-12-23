"""Install only in the two idle reactive runtimes. Validate their real plan entrypoints."""
from pathlib import Path
import hashlib,subprocess,sys,os,shutil,time
from switch155 import M,G,S,W,B,OPS,write,read
from run152 import PY,ENV
import fast156

def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def idle():
    assert (G/'handoff154/started.json').exists() and not (G/'handoff154/finished.json').exists()
    assert not (S/'extension154').exists() and not (S/'careful155').exists()

def main():
    idle()
    src=read(W/'future.json')['source']
    shift=read(W/'dispatch.json')['source']
    assert all(sha(G/k)==v for k,v in src.items())
    assert all(sha(G/k/'eval142.py')==v for k,v in shift.items())
    p=read(M/'paired156.json');r=read(M/'wire156.json')
    assert p['n']==p['matched']==27 and p['optimized']<p['native']
    assert r['n']==r['matched']==17 and r['helper']==sha(M/'fast156.py')
    assert not (M/'installed156.json').exists()
    refs={}
    backup=W/'originals156'
    backup.mkdir(exist_ok=True)
    for name in ('eval155ext','eval155'):
        d=G/name
        controller=d/'reactive142.py'
        assert not controller.is_symlink() and not (d/'fast156.py').exists()
        assert sha(controller)==src['eval155ext/reactive142.py']
        assert all(sha(d/a)==src['eval155ext/'+a]for a in ('rules155.py','verify148.py'))
        code=fast156.patch(controller.read_text())
        compile(code,str(controller),'exec')
        assert hashlib.sha256(code.encode()).hexdigest()==r['hash']
        old=backup/name
        old.mkdir(exist_ok=True)
        copy=old/controller.name
        if not copy.exists():shutil.copy2(controller,copy)
        assert sha(copy)==sha(controller)
        refs[controller]=(copy,code)
    try:
        idle()
        hashes={}
        for f,(old,code)in refs.items():
            dest=f.with_name('fast156.py')
            shutil.copy2(M/'fast156.py',dest)
            assert sha(dest)==r['helper']
            write(f,code)
            assert sha(f)==r['hash']
            hashes[f.parent.name]=[sha(f),sha(dest)]
        for key in ('evaluate154.py','careful155.py'):
            subprocess.run([PY,'-Bu',M/key,'plan'],cwd=B,env=dict(ENV,CUDA_VISIBLE_DEVICES=''),check=True)
        idle()
        out=dict(installed=time.strftime('%F %T'),historical=src['eval155ext/reactive142.py'],files=hashes,
                 groups=[19,3],lanes=24,steps=p['steps'],ipc=r['n'],pairs=p['matched'],
                 helpers={k:sha(OPS/k) for k in ('sim_control110.py','sim_cpu79.py','sim_drawer_gate78.py')})
        write(M/'installed156.json',out);print(out,flush=True)
    except BaseException:
        for f,(old,code)in refs.items():
            if f.read_text()==code:write(f,old.read_text())
            helper=f.with_name('fast156.py')
            if helper.exists() and sha(helper)==r['helper']:helper.unlink()
        raise
if __name__=='__main__':main()
