"""CPU-only pack, read through the actual loader and record immutable admission receipts.

Run in the X Python. The script does not start, pause or resume training.
"""
import fcntl
import subprocess
from poolplus186 import *

def finish():
    assert os.environ.get('CUDA_VISIBLE_DEVICES','')==''
    os.environ.update(CUDA_VISIBLE_DEVICES='',X186_POOLSET='full',X186_EXTERNAL_PIN='1',X186_SEM_RATE='0.5')
    from poolplus_stream import LOCAL
    home,labels=dirs('full')
    with (BASE/'plus_complete.lock').open('a+b') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        def run(*args):
            print('start',*args,flush=True)
            subprocess.run([sys.executable,'-Bu',*args],cwd=BASE,check=True)
        while not (DATA/'pool.json').is_file():
            time.sleep(3.)
        final=read(DATA/'pool.json')
        planned=read(DATA/'frozen.json')
        assert final['complete'] and final['starts']==planned['starts']
        assert [r['key']for r in final['items']]==[r['key'] for r in planned['items']]
        assert read(DATA/'seed.json')['items']==final['items'][:3]
        assert not (home/'x186/run/latest.json').exists()
        run('poolplus186.py','full')
        prev=None
        while True:
            missing=[r['key'] for r in final['items'][3:] if not (LOCAL/(r['key']+'.safetensors')).is_file()]
            if not missing:break
            if len(missing)!=prev:
                print('awaiting labels',len(missing),missing[:3],flush=True)
                prev=len(missing)
            time.sleep(2.)
        run('poolplus_stream.py','pack')
        run('train185.py','check')
        out=home/'x186'
        check=read(out/'check_poolplus.json')
        assert check['passed'] and check['draws']==sha(out/'draws.npy')
        save(out/'ready_poolplus.json',dict(check,done=time.time(),hashes={n:sha(out/n) for n in [
            'draws.npy','lookup.npy','proprio.npy','actions.npy','prepared.json','sources.json','prompts.json']}))
        print('ready',time.time(),flush=True)


if __name__=='__main__':
    finish()
