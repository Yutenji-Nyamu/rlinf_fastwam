"""Production GAR 159, inside the owner of the existing 5/6 pair. No service before 80k cleanup."""
import json,os,sys,time,math,traceback,subprocess,statistics,shutil,hashlib
from pathlib import Path
from switch155 import M,G,B,read,write
from run152 import PY,env,ENV,JOBS
from handoff158 import Q,D,idle,chain
from build159 import W,directory,trial
import maps159
J=JOBS/'gar159-one'
O=G/'style-selection159'
def mark(name,**values):
    r=dict(time=time.time(),pid=os.getpid(),stage='gar159_'+name,cards=[5,6],task='put_object_cabinet',**values)
    print(time.strftime('%F %T'),r,flush=True)
    write(W/'running.json',r)
    write(Q,r)
    with (W/'history.jsonl').open('a') as f:print(json.dumps(r),file=f)
def choose(trials):
    legal=[]
    for r in trials:
        if not r.get('ok') or not r.get('updated'):continue
        w=r['batch']
        if not math.isfinite(r['samples_s']) or r['samples_s']<=0:continue
        if min(r['hits'])<12-128//w:continue
        if w==64 and (max(r['reserved_gib'])>77.5 or max(r.get('gpu_peak_mib',[0]))>79000):continue
        legal.append(r)
    base=next(r for r in legal if r['batch']==32)
    # Allow the larger optimizer batch only when the same-input pilot actually gains throughput.
    win=[r for r in legal if r['batch']==64 and r['samples_s']>=1.10*base['samples_s']]
    top=max(win,key=lambda x:x['samples_s']) if win else base
    return [(top['batch'],top['layers'])]+([(32,12)] if win else [])
def run_cmd(h,mode):
    idle()
    started=time.time()
    subprocess.run([PY,'-Bu',h/'train142.py',mode],cwd=B,env=dict(env(h),CUDA_VISIBLE_DEVICES='5,6'),check=True)
    idle()
    return round(time.time()-started,2)
def sampler(h):
    return (h/'style_data152.py').read_bytes()
def probe(h,w,l):
    mark('verify_batch',batch=w,layers=l)
    sec=run_cmd(h,'probe')
    d=read(h/'passed143.json')
    a,b=d['rows']
    for r in [a,b]:
        assert r['cache']['shared130'] and r['cache']['warm_batches']>=12-128//w
        assert r['follow'] and r['recovery'] and r['styles'] and not r['cache']['conflicts']
    t=statistics.median([max(x,y)for x,y in zip(a['step_seconds'][5:11],b['step_seconds'][5:11])])
    assert math.isfinite(t)and t>0
    report=dict(batch=w,layers=l,wall=sec,median=t,windows_s=w/t,allocated=[r['allocated']for r in [a,b]],
           reserved=[r['reserved']for r in [a,b]],hit=[r['cache']['warm_batches']for r in [a,b]],updates=d['updates'])
    write(W/f'production-probe-{w}-{l}.json',report)
    return report
def endstep():
    return int(read(J/'retention118.json')['latest']) if (J/'retention118.json').exists()else 0
def train(w,l):
    h=directory(w,l)
    assert sampler(h)==(M/'style_data159.py').read_bytes()
    edges=[0,33500,66500,100000]if w==32 else [0,25000,50000,75000,100000]
    for p,stop in enumerate(edges[1:]):
        begin=endstep()
        if begin>=stop:continue
        assert begin>=edges[p]and begin%500==0
        phase=W/'active'/f'{w}-{p}'
        write(h/'active159.json',dict(part=p,map=str(phase/'slots.npy')))
        with maps159.lease(phase)as x:
            trial(h,['images',w,l])
            if begin==0:
                r=probe(h,w,l)
                baseline=next(z for z in read(M/'short158.json')['trials']if z['batch']==32 and z.get('ok'))
                if w==64 and (r['windows_s']<1.05*baseline['samples_s'] or max(r['reserved'])>77.5):
                    raise ValueError('B64 margin not confirmed in production cache')
            mark('fill',batch=w,layers=l,part=p,slots=x['slots'],host_gib=x['gib'])
            duration=run_cmd(h,'fill')
            # Verify each representative slot was published by both ranks jointly.
            with open(x['index'][0],'rb')as f:active=f.read()[::33].count(1)
            assert active==x['slots'],(active,x['slots'])
            assert shutil.disk_usage(JOBS).free>22*2**30
            write(W/'chosen.json',dict(batch=w,layers=l,steps=100000,segments=edges,starts=116079))
            mark('train',target=100000,segment_end=stop,batch=w,retained=l,part=p,resume=begin,cache=active,
                 directory=str(J),fill_s=duration,starts=116079)
            elapsed=run_cmd(h,'run')
            assert endstep()==stop
            ck=J/'checkpoints'/f'global_step_{stop}'
            assert read(ck/'size_complete.json')['step']==stop
            a,b=[read(J/f'train143-{rank}.json')for rank in (0,1)]
            assert all(t['step']==stop and not t['cache']['conflicts'] and not t['cache']['error']for t in [a,b])
            write(W/f'part{p}.json',dict(begin=begin,end=stop,fill=duration,seconds=elapsed,
                   windows_s=(stop-begin)*w/elapsed,hits=[t['cache']['warm_batches'] for t in (a,b)],
                   reserved=[t['reserved']for t in (a,b)],available=maps159.available()))
        write(h/'last159.json',dict(step=stop,segments=edges))
def paths():
    rec=read(J/'retention118.json')
    loss=read(J/'checkpoint-loss-history.json')
    assert len(loss)==200 and rec['latest']==100000
    best=min((int(k)for k in loss if int(k)not in (100000,90000)),key=lambda s:(float(loss[str(s)]),s))
    assert rec['evaluation']==[100000,best,90000]
    result=[J/'checkpoints'/f'global_step_{s}'for s in rec['evaluation']]
    assert all((p/'actor/model_state_dict/full_weights.pt').stat().st_size>1e8 and p.resolve()==p for p in result)
    return result
def background(file,args):
    path=W/(file+'.log')
    with path.open('a')as log:
        proc=subprocess.Popen(['nice','-n','12',sys.executable,'-Bu',M/file,*args],cwd=B,stdin=subprocess.DEVNULL,
             env=dict(ENV,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                      PYTHONPATH=str(B/'ops')),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    write(W/(file+'.pid'),str(proc.pid))
    return proc
def prepare():
    assert read(D/'capture.json')['rows']['ticks']==98648
    mark('complete_recovery',episodes=20)
    for attempt in range(2):
        try:
            subprocess.run([sys.executable,'-Bu',M/'recovery159.py','record'],cwd=B,env=dict(ENV,CUDA_VISIBLE_DEVICES=''),check=True)
            break
        except subprocess.CalledProcessError:
            if attempt:raise
            idle()
    assert read(M/'receipts159.json')['count']==20
    background('pub159.py',['start'])
    # capacity158 is already running, with its own post-render identity check.
    for _ in range(45):
        if (M/'post158.json').exists():break
        time.sleep(4)
    if not (D/'pixel-index158.npz').exists():
        from map158 import main
        main(True)
    pixels=read(M/'pixels158.json')
    assert pixels['rows']==94283 and pixels['tagged_ambiguities']==0 and pixels['zero_ambiguities']==0
    maps159.allmaps(True)
def service():
    saved=read(Q)
    assert saved['stage']=='gar152_eval154' and saved['steps'][0]==80000
    chain(saved['pid'],[M/'extension154.py',M/'resume157.py',M/'gate157.py'])
    assert read(JOBS/'gar154-one/retention118.json')['latest']==80000
    assert read(M/'queue159.json')['status']=='armed' and not (W/'finished.json').exists()
    import arm159
    assert arm159.payload()==read(M/'queue159.json')['source']
    idle()
    write(W/'previous.json',saved)
    try:
        prepare()
        options=choose(read(M/'short158.json')['trials'])
        for i,(w,l)in enumerate(options):
            try:train(w,l);break
            except Exception:
                traceback.print_exc()
                if J.exists() or i==len(options)-1:raise
                idle()
        models=paths()
        mark('evaluate',steps=[int(p.name[12:])for p in models],groups=19,episodes=3648,follow=93,lanes=24)
        cpu=background('reply159.py',['score',*models])
        if not (O/'overall.json').exists():
            subprocess.run([PY,'-Bu',M/'eval159.py','run',*models],cwd=B,check=True,env=dict(ENV,CUDA_VISIBLE_DEVICES='5,6'))
        assert read(O/'overall.json')['episodes']==3648
        write(W/'finished.json',dict(time=time.time(),episodes=3648,follow_cpu_exit=cpu.poll(),selection=read(J/'retention118.json')['evaluation']))
    except BaseException:
        write(W/'failed.json',dict(time=time.time(),step=endstep(),detail=traceback.format_exc()[-2300:]))
        raise
    finally:
        idle()
        if read(Q).get('pid')==os.getpid():write(Q,dict(saved,time=time.time()))
if __name__=='__main__':
    assert __debug__ and sys.argv[1]=='run'
    service()
