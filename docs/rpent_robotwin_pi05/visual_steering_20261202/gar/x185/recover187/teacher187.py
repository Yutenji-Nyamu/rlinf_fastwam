"""Share the established X186 encoder and calibration. Only new recovery episodes get new shards."""
from cohort187 import *
sys.path.insert(0,str(M/'xplus186'))
import poolplus_stream as stream
import time
LABELS=Path.home()/'gar183/pool187'
stream.LOCAL=LABELS/'by_key'
stream.DATA=D
stream.folder=lambda r:D/'frames'/r['key']
stream.SEED=[]
stream.SKIP=set()

def worker():
    gpu=os.environ['CUDA_VISIBLE_DEVICES']
    assert gpu in ('5','6')
    while not (D/'pool.json').exists() and not ((D/'partial.json').exists() and read(D/'partial.json')['items']):
        time.sleep(3)
    assert stream.torch.cuda.device_count()==1
    import fcntl,subprocess
    stream.torch.set_num_threads(2)
    free=int(subprocess.check_output(['nvidia-smi','--id='+gpu,'--query-gpu=memory.free','--format=csv,noheader,nounits']))
    assert free>=8192
    stream.torch.cuda.set_per_process_memory_fraction(5.8*2**30/stream.torch.cuda.get_device_properties(0).total_memory,0)
    out=stream.LOCAL;out.mkdir(parents=True,exist_ok=True)
    with stream.torch.inference_mode(),(out/f'gpu{gpu}.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        model=stream.teacher.teacher().cuda()
        while True:
            ready=(D/'pool.json').is_file()
            current=read(D/('pool.json'if ready else 'partial.json'))['items']
            missing=[r for r in current if not (out/(r['key']+'.safetensors')).is_file()]
            if not missing and ready:return
            for r in missing:
                assert r['key']==key(r['t'],r['seed'])
                with (out/(r['key']+'.lock')).open('a+')as reserved:
                    try:fcntl.flock(reserved,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:continue
                    stream.one(model,r,'encode')
            time.sleep(2)
if __name__=='__main__':
    if sys.argv[1]=='worker':worker()
    else:print('teacher',stream.teacher.DIGEST,stream.LOCAL)
