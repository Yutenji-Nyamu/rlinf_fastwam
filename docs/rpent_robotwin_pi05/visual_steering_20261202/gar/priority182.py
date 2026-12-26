"""Reserve 5+6 for current work. Keep the previous, resumable 50-task sweep at the tail."""
import os,sys,time,subprocess,fcntl,json,shutil
from pathlib import Path
A=Path(__file__).resolve().parent
M=A.parent
F=M/'round181order'
D=M/'multi181'
W=F/'frames'
sys.path.insert(0,str(A.parents[4]/'ops'))
from size_runtime import environment,B,AP
from size_official_cohort import read,save
def old():
    jobs={}
    for f in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            if f.stat().st_uid!=os.getuid():continue
            args=f.read_bytes().decode(errors='ignore').rstrip(chr(0)).split(chr(0))
            if len(args)>=3 and args[-3:-1]==[str(F/'order181capture.py'),'capture']:
                jobs[args[-1]]=int(f.parent.name)
        except OSError:pass
    return jobs

def allocations():
    r=subprocess.check_output(['nvidia-smi','-i','5,6','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=100)
    return {int(i):[u.strip(),int(m),int(p)]for i,u,m,p in (l.split(',')for l in r.splitlines())}

def log(doc):
    doc['t']=time.strftime('%m-%d %T')
    print(json.dumps(doc),flush=True)
    save(A/'collect.json',doc)
def main():
    lock=(A/'collect.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert (D/'pause').exists()
    plan=read(F/'plan181.json')['order']
    keys=[t['key']for t in plan]
    assert len(set(keys))==len(keys)==78
    # Capture function and checks retained. Only substitute the bound physical card.
    text=(F/'order181capture.py').read_text().split('def main():')[0]
    assert text.count("scope['physical_gpu']==6")==1
    text=text.replace("scope['physical_gpu']==6","scope['physical_gpu'] in (5,6)").replace("os.environ['CUDA_VISIBLE_DEVICES']=='6'","os.environ['CUDA_VISIBLE_DEVICES']==str(scope['physical_gpu'])")
    worker=F/'capture182.py'
    text+="\nif __name__=='__main__':\n    try:capture(sys.argv[1]);os._exit(0)\n    except BaseException:traceback.print_exc();os._exit(1)\n"
    compile(text,str(worker),'exec');worker.write_text(text)
    env={}
    for gpu in (5,6):
        x=environment(gpu);x.update(SIM_TWIN_TASK='put_object_cabinet',NUMBA_NUM_THREADS='1',RAYON_NUM_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        x['PYTHONPATH']+=':'+str(B/'ops')+':'+str(M.parent/'eval143')
        scope=read(Path(x['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))
        assert scope['physical_gpu']==gpu and scope['marker_path']==x['LD_PRELOAD']
        env[gpu]=x,scope['gpu_uuid']
    active={};tries={};authorized=set()
    while True:
        for k,(p,card,t)in list(active.items()):
            if p.poll() is None and time.monotonic()-t>4200:
                p.kill();p.wait()
            if p.poll() is not None:del active[k]
        legacy=old()
        done=[k for k in keys if (W/k/'pass.json').is_file()]
        if len(done)==78 and not active and not legacy:break
        try:res=allocations()
        except (subprocess.SubprocessError,OSError):time.sleep(8);continue
        space=shutil.disk_usage(A).free/2**30
        pending=[k for k in reversed(keys) if k not in legacy and k not in active and k not in done and tries.get(k,0)<2]
        log(dict(complete=len(done),inherited=len(legacy),slots={k:[v[0].pid,v[1]]for k,v in active.items()},mem={i:v[1:]for i,v in res.items()},missing=len(pending),free=round(space,1)))
        if not active and not legacy and not pending:raise RuntimeError([k for k in keys if k not in done])
        if space<25 or (A/'collect.pause').exists():time.sleep(12);continue
        for card in [5,6]:
            x,uuid=env[card]
            assert uuid==res[card][0]
            if res[card][1]<512 or (card==6 and legacy):authorized.add(card)
            if card not in authorized:continue
            if card==5 and not (D/'current.json').is_file():continue
            if card==5 and read(D/'current.json')['phase'] not in ('paused','incomplete','finished'):continue
            count=sum(d==card for p,d,t in active.values())+(len(legacy)if card==6 else 0)
            for _ in range(min(14-count,max(0,(69000-res[card][1])//4700))):
                if not pending:break
                k=pending.pop(0)
                if (W/k/'pass.json').exists():continue
                with (W/f'{k}.both.log').open('ab')as f:
                    p=subprocess.Popen([AP,'-Bu',worker,k],cwd=B/'rpent',env=x,stdout=f,stderr=f,stdin=subprocess.DEVNULL)
                active[k]=(p,card,time.monotonic());tries[k]=tries.get(k,0)+1
                time.sleep(.75)
        time.sleep(9)
    rows=[read(W/k/'pass.json')for k in keys]
    assert all(s['stable']and s['success']for s in rows)
    save(W/'candidates.json',rows)
    save(F/'capture6_done.json',dict(done=True,total=78,captured=78,starts=sum(s['stop']for s in rows)))
    log(dict(complete=78,starts=sum(s['stop']for s in rows),released=True))
if __name__=='__main__':main()
