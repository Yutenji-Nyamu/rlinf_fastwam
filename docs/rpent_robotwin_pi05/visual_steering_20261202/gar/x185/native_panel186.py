"""Queue 186 native X in the preceding owner's exclusive two-GPU lease. No new GPU owner."""
from pathlib import Path
import os,sys,time,hashlib,subprocess,tempfile,traceback
from unittest.mock import patch
from native48 import read,check_bank,PANEL,noise_seed

HERE=Path(__file__).resolve().parent
M=HERE.parent
A=M/'five182'
G=M.parent
H=G/'handoff182'
O=H/'native186'
X=M/'x185b128'
R=M/'baseline183'
D=G/'main185-joint-64-12'
WEIGHTS=Path.home()/'gar183/models/xvla'
sys.path[:0]=list(map(str,[A,X,M,G.parents[2]/'ops']))
import eval182 as w
import half182 as mid
from eval185 import XPY,model_env
from size_official_cohort import save

SERVICE=HERE/'native_service186.py'
PANEL_DOC=read(PANEL)
REV=PANEL_DOC['weights']['weights']['model.safetensors']['sha256']


def check():
    assert __debug__ and w.CARDS==(5,6)
    assert all((X/'evalext'/name).is_file() and hashlib.sha256((X/'evalext'/name).read_bytes()).hexdigest()==sha
               for name,sha in read(X/'evalext/manifest.json')['installed'].items())
    assert Path(w.AP).is_file() and XPY.is_file()
    assert all((R/x).is_file() for x in ['xpolicy.py','src/xvla/evaluation/robotwin-2.0/client.py'])
    assert [x['task'] for x in PANEL_DOC['tasks']]==w.TASKS and len(w.TASKS)==5
    for t,item in enumerate(PANEL_DOC['tasks']):
        path=w.D/'tasks'/item['task']/'bank.json'
        check_bank(item,path)
        with mid.match(t,path):
            assert w.read(path)['seeds'][:48]==[c[0] for c in item['cases']]
    with (WEIGHTS/'model.safetensors').open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==REV
    for card in w.CARDS:
        cfg=w.environment(card)
        assert str(card)==cfg['CUDA_VISIBLE_DEVICES']
        scope=read(Path(cfg['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))
        assert scope['physical_gpu']==card and scope['marker_path']==cfg['LD_PRELOAD']
    return dict(weights=REV,tasks=5,scenes=240,cards=list(w.CARDS),horizon=30,denoise=10)


def client_env(cfg):
    cfg['NATIVE186_SOCKET']=os.environ['NATIVE186_SOCKET']
    cfg['SOLVER_CACHE_VERIFIED']=str(M.parents[2]/'solver-cache-verified.json')
    cfg['PYTHONPATH']+=os.pathsep+str(M/'multi181')
    return cfg


def record(task,out):
    name=w.TASKS[task]
    b=mid.bank(task)
    seeds=[c[0] for c in PANEL_DOC['tasks'][task]['cases']]
    left,rr=w.receipts(out,task,[5],seeds,REV,b)
    assert not left and len(rr)==48
    stats=[]
    for z in rr:
        assert z['space']=='ee' and not z['reactive'] and z['settle']==200
        assert z['text']==b['by_seed'][str(z['seed'])]['text']
        assert len(z['calls'])==len(z['events'])==(z['steps']+29)//30
        for k,e in enumerate(z['events'],1):
            assert e['request']['noise_seed']==noise_seed(name,z['seed'],k)
            assert e['audit']['native'] and e['audit']['steps']==10
        stats.append(dict(seed=z['seed'],success=z['success'],stable=z['stable'],
            steps=z['steps'],calls=len(z['calls']),by300=z['success'] and z['steps']<=300))
    score=dict(task=name,revision=REV,n=len(rr),success=sum(s['success'] for s in stats),
       stable=sum(s['success'] and s['stable'] for s in stats),by300=sum(s['by300'] for s in stats),
       failures=[s['seed'] for s in stats if not s['success']],cases=stats)
    save(out/str(task)/'native.json',score)
    return score


def panel():
    check()
    out=O/'scores'
    out.mkdir(exist_ok=True,parents=True)
    pool=w.Resident()
    raw=w.launch
    def launch(client,cmd,cfg,log):
        assert client and cmd[2].name=='rollout182.py'
        cmd[2]=SERVICE
        return raw(client,cmd,client_env(cfg),log)
    def note(dst,stage,**fields):
        save(O/'progress.json',dict(time=time.time(),stage=stage,**fields))
    with tempfile.TemporaryDirectory(dir='/tmp',prefix='x186-') as spot,patch.object(w,'launch',launch),patch.object(w,'note',note):
        os.environ['NATIVE186_SOCKET']=spot
        t0=time.monotonic()
        try:
            for card in w.CARDS:
                env=model_env(card)
                env.update(NATIVE186_SOCKET=spot,HF_HOME=str(Path.home()/'gar183/cache'))
                with (O/f'policy-{card}.log').open('ab') as log:
                    pool[card]=subprocess.Popen([XPY,'-Bu',SERVICE,'policy',str(card),WEIGHTS],
                         env=env,cwd=HERE,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
            while not all((Path(spot)/str(card)).is_socket() for card in w.CARDS):
                if any(p.poll()!=None for p in pool.values()) or time.monotonic()-t0>420:
                    raise RuntimeError('policy failed to load')
                time.sleep(1)
            save(O/'load.json',dict(elapsed=time.monotonic()-t0,weights=REV))
            history=read(H/'mid182/panel.json') if (H/'mid182/panel.json').exists() else {}
            scores=[]
            lanes=0
            for t,name in enumerate(w.TASKS):
                def group(n,width):
                    with mid.match(t,w.D/'tasks'/name/'bank.json'):
                        return w.group(out,t,[5],pool,width,REV,n,history=history.get(name,{}).get('reactive',{}))
                if (out/str(t)/'native.json').exists():
                    scores.append(record(t,out))
                    continue
                if lanes==0:
                    # Capacity ramps count towards the actual 48. Reuse processes for all tasks.
                    baseline=[int(k[1]) for k in w.base.resources()['gpu']]
                    growth=[0,0]
                    peak=baseline
                    n=0
                    for width in (4,12,24):
                        if lanes and max(p+(width-lanes)//2*c for p,c in zip(peak,growth))>=76500:break
                        n+=width
                        report=group(n,width)
                        peak=report['peak_mib']
                        growth=[max(1,(p-b)/(width//2)) for p,b in zip(peak,baseline)]
                        lanes=width
                        save(O/'capacity.json',dict(lanes=lanes,peak=peak,base=baseline,per_worker=growth))
                group(48,lanes)
                r=record(t,out)
                scores.append(r)
                print(name,r['success'],r['stable'],time.ctime(),flush=True)
                save(O/'summary.json',scores)
                if t<4 and time.monotonic()-t0>1500:
                    return 'yield'
            assert len(scores)==5 and sum(r['n']for r in scores)==240
            save(O/'done.json',dict(tasks=5,rev=REV,rollouts=240,success=sum(r['success'] for r in scores),
                 stable=sum(r['stable'] for r in scores),at=time.time()))
            return 'complete'
        finally:
            pool.release()
            for pr in pool.values():w.end(pr)


def within_fill():
    # The main queue already holds foreground.lock and owner.lock. Only its direct fill may invoke us.
    f=read(A/'foreground.json')
    part=f.get('part',-1)
    if f.get('phase')!='fill' or f.get('name')!='pi185_train' or not 5<=part<29:return
    cfg=read(O/'queue.json')
    if (O/'done.json').exists() or (O/'blocked.json').exists() or cfg['owner']!=f['pid']:return
    tag=O/f'part-{part}.json'
    if tag.exists() or any(A.glob('hold.*')) or (A/'pause').exists():return
    parent=Path('/proc',str(os.getppid()))
    assert int((parent/'status').read_text().split('PPid:')[1].split()[0])==f['pid']
    assert str(D/'train142.py').encode() in (parent/'cmdline').read_bytes().split(b'\0')
    assert read(w.Q)['pid']==f['pid']==int((A/'run182.pid').read_text())
    assert os.environ['CUDA_VISIBLE_DEVICES']=='5,6' and (w.D/'pause').exists()
    job=w.JOBS/'gar185-five'
    assert read(job/'retention118.json')['latest']==f['at']
    assert read(job/f"checkpoints/global_step_{f['at']}/size_complete.json")['step']==f['at']
    assert all(hashlib.sha256((HERE/k).read_bytes()).hexdigest()==sha for k,sha in cfg['code'].items())
    start=time.time()
    save(tag,dict(at=f['at'],owner=f['pid'],phase='start',time=start))
    try:
        w.idle()
        state=panel()
    except Exception:
        save(O/'blocked.json',dict(part=part,at=f['at'],message=traceback.format_exc()[-1800:]))
        traceback.print_exc()
        state='check'
    finally:
        w.idle()
    save(tag,dict(at=f['at'],owner=f['pid'],phase=state,elapsed=time.time()-start))


if __name__=='__main__':
    if sys.argv[1]=='check':print(check())
    elif sys.argv[1]=='fill':within_fill()
    else:raise ValueError(sys.argv[1:])
