"""Activate only for the live front163 lease. Keep the unmodified B entry for rollback."""
import os
import subprocess
import sys
import time
from hashlib import sha256
from hold166 import owner, read, write, R, Z, W
from switch155 import M, B, G

HOOK = '''
if sys.argv[1]=='run' and (M.parent/'handoff163/159-error.json').is_file() and not (M.parent/'handoff163/159-done.json').exists():
    import os,subprocess
    base=M.parent.parents[2]
    entry=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH=str(base/'ops'))
    subprocess.run([sys.executable,'-Bu',M/'rescue166.py','run'],cwd=base,env=entry,check=False)
'''
def main():
    assert __debug__ and sys.argv[1]=='activate'
    controller=read(Z/'saved.json')['controller']
    assert owner(controller) and controller==read(W/'running.json')['pid']
    assert not (Z/'return.json').exists() and not (Z/'159-error.json').exists()
    assert (R/'test166.py.test.log').read_text().startswith('OK:')
    assert 'tested ' in (R/'rescue166.py.test.log').read_text()
    for k in ('hold166.py','rescue166.py','test166.py'):
        assert sha256((M/k).read_bytes()).hexdigest()==(R/('deployed-'+k)).read_text()
    target=M/'reB163.py'
    assert target.resolve()==target and target.stat().st_uid==os.getuid()
    prior=target.read_bytes()
    assert sha256(prior).hexdigest()=='c108da4c42ca119cbaffb2b175faa85b0523fe1e103bad0ce9026a06b6e44501'
    key="M=Path(__file__).resolve().parent\n"
    assert prior.decode().count(key)==1
    revised=prior.decode().replace(key,key+HOOK)
    compile(revised,str(target),'exec')
    assert revised.replace(HOOK,'').encode()==prior
    with (R/'reB163.before').open('xb')as f:f.write(prior)
    with (R/'hold.log').open('ab')as log:
        child=subprocess.Popen([sys.executable,'-Bu',M/'hold166.py'],env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),
               cwd=B,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
    for _ in range(25):
        if (R/'hold.json').exists() and read(R/'hold.json').get('held'):break
        time.sleep(.4)
    assert child.poll() is None and read(R/'hold.json')['lease']['pid']==child.pid
    assert target.read_bytes()==prior and owner(controller)
    write(target,revised)
    assert target.read_text()==revised
    rec=dict(time=time.time(),controller=controller,holder=child.pid,
             old=sha256(prior).hexdigest(),new=sha256(target.read_bytes()).hexdigest())
    write(R/'armed.json',rec)
    print('armed',controller,child.pid,rec['new'][:12])
if __name__=='__main__':
    main()
