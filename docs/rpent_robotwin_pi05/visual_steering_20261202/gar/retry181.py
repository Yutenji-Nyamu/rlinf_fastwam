"""Finish missing order captures if the time budget of the original batch ran out."""
import sys, time, os, subprocess, json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
D=Path(__file__).resolve().parent
M=D.parent
F=M/'round181order'
W=F/'frames'
sys.path[:0]=[str(F),str(M),str(D.parents[4]/'ops')]
from size_runtime import environment,B,AP
from size_official_cohort import save,read

def alive(pid,program):
    f=Path(f'/proc/{pid}/cmdline')
    try:return f.stat().st_uid==os.getuid() and str(program) in f.read_bytes().decode(errors='ignore').split(chr(0))
    except OSError:return False

def main():
    keys=[z['key']for z in read(F/'plan181.json')['order']]
    assert len(set(keys))==78
    if sys.argv[1]=='adopt':
        # Preserve the already active captures without their old wall-time limit.
        # The previous launcher exits before any new slot can be assigned.
        while not (D/'adopted.json').is_file():time.sleep(1)
        meta=read(D/'adopted.json')
        assert not alive(meta['parent'],F/'order181capture.py')
        assert not alive(meta['retry'],D/'retry181.py')
        started=time.monotonic()
        while any(alive(pid,F/'order181capture.py') for pid in meta['workers']):
            if time.monotonic()-started>4200:raise RuntimeError('outstanding capture still running')
            time.sleep(3)
    else:
        while alive(int(sys.argv[1]),F/'order181capture.py'):time.sleep(15)
    def missing():return [k for k in keys if not(W/k/'pass.json').exists()]
    jobs=missing()
    print('missing',jobs,flush=True)
    if not jobs and (F/'capture6_done.json').exists():return
    x=environment(6)
    x.update(SIM_TWIN_TASK='put_object_cabinet',NUMBA_NUM_THREADS='1',RAYON_NUM_THREADS='1')
    x['PYTHONPATH']+=':'+str(B/'ops')+':'+str(M.parent/'eval143')
    scope=read(Path(x['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))
    assert scope['physical_gpu']==6 and scope['marker_path']==x['LD_PRELOAD']
    def run(k):
        for attempt in range(2):
            while True:
                if (D/'pause').exists():return
                uuid,used=subprocess.check_output(['nvidia-smi','-i','6','--query-gpu=uuid,memory.used','--format=csv,noheader,nounits'],text=True).strip().split(',')
                assert scope['gpu_uuid']==uuid
                mine=(D/'net6.pid').exists() and alive(int((D/'net6.pid').read_text()),B/'ops/cabinet_policy73.py')
                private=sys.argv[1]=='adopt' and not (F/'capture6_done.json').exists()
                if (mine and int(used)<68000) or (private and int(used)<60000) or (int(used)<200 and not (F/'capture6_done.json').exists()):break
                if int(used)<200 and read(D/'current.json')['phase'] in ('finished','incomplete'):break
                time.sleep(20)
            print('retry',k,attempt,time.time(),flush=True)
            with (W/f'{k}.retry.log').open('ab')as f:
                try:
                    subprocess.run([AP,'-Bu',F/'order181capture.py','capture',k],cwd=B/'rpent',env=x,stdout=f,stderr=f,timeout=4200)
                except subprocess.TimeoutExpired:continue
            if (W/k/'pass.json').is_file():break
    parallel=12 if sys.argv[1]=='adopt' and not (F/'capture6_done.json').exists() else 1
    with ThreadPoolExecutor(parallel) as pool:list(pool.map(run,jobs))
    if (D/'pause').exists():return
    save(W/'candidates.json',[read(f) for f in sorted(W.glob('*/pass.json'))])
    save(F/'retry181.json',dict(retried=jobs,unresolved=missing()))
    if not (F/'capture6_done.json').exists():
        save(F/'capture6_done.json',dict(done=True,total=78,captured=78-len(missing())))
        return
    if missing():raise RuntimeError(missing())
    for _ in range(80):
        if (W/'order181_audit.json').exists():break
        time.sleep(3)
    if not (W/'order181_audit.json').exists() or not read(W/'order181_audit.json')['valid']:
        subprocess.run([sys.executable,'-Bu',F/'order181view.py','--finish'],cwd=F,check=True)
    for _ in range(60):
        if read(F/'next.json')['episodes']==604:return
        if not alive(int((D/'join-wait.pid').read_text()),D/'join181.py'):break
        time.sleep(5)
    if not alive(int((D/'join-wait.pid').read_text()),D/'join181.py') and read(F/'next.json')['episodes']!=604:
        subprocess.run([sys.executable,'-Bu',D/'join181.py','wait'],cwd=D,check=True)
if __name__=='__main__':main()
