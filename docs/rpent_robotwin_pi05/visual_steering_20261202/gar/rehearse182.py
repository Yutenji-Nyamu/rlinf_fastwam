"""On identical RGB and original raw actions, compare each branch decision and every output channel."""
from pathlib import Path
import os,json,sys,traceback,time,resource
A=Path(__file__).resolve().parent
W=A.parents[1]/'handoff182'
P=W/'task-probe'
ORIG=P/'lanes-4'
ALT=P/'carried'
def read(path):return json.loads(path.read_bytes())
def run(t,side):
    from vulkan182 import init_sapien
    init_sapien(ALT)
    from rollout182 import (gc,close,scene,execute,Tracer,contract,tasks,D,np,write,clean)
    from size_solver_cache import enable
    from robotwin.envs import vector_env
    enable();contract()
    card=int(os.environ['CUDA_VISIBLE_DEVICES'])
    g=read(Path(os.environ['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))
    assert g['marker_path']==os.environ['LD_PRELOAD'] and g['physical_gpu']==card and card in (5,6)
    b=read(D/'tasks'/tasks[t]/'bank.json')
    seed=b['seeds'][side];item=b['by_seed'][str(seed)]
    class Replay:
        def __init__(self,f,r):
            self.ix=0
            self.history=r['events']
            self.values=np.load(f/'tape.npz')['raw']
        def predict(self,packed):
            i=self.ix;self.ix+=1
            request=self.history[i]['request']
            assert clean(packed['_collection_request'])==request,(t,side,i,'condition mismatch')
            return dict(request=packed['_collection_request'],action=self.values[i].copy(),batch_id=0,batch_size=1)
    display=None
    try:
        for ch in [5,6,7,8]:
            key=f'{t}/{ch}/{seed}';source=ORIG/key;dest=ALT/key
            r=read(source/'result.json')
            rp=Replay(source,r);client=Tracer(rp)
            before=time.monotonic()
            ep=scene(t,seed,item,b)
            setup=time.monotonic()-before
            if display is None:display=ep
            try:execute(ep,ch,True,display.task,dest,item,b,client,setup,dict(revision=r['checkpoint']))
            finally:
                if ep is not display:close(ep)
            z=read(dest/'result.json')
            issues=[k for k in r['hashes']if r['hashes'][k]!=z['hashes'][k]]
            for k in ['steps','seed','success','limit','text','calls','scenes']:
                if r[k]!=z[k]:issues.append(k)
            def decisions(p):return [json.loads(x)for x in (p/'reaction.jsonl').read_text().splitlines()]
            a,d=decisions(source),decisions(dest)
            if a!=d:issues.append('decisions')
            entry=dict(task=t,channel=ch,seed=seed,disagreement=issues,steps=z['steps'],
                       decisions=len(a),alternatives=sum(x['second']is not None for x in a),
                       swaps=sum(x['accepted']for x in a),accepted=z['carried']['accepted'],
                       replayed=z['carried']['replayed'],new=z['preview_s']+z['execution_s'],
                       old=r['preview_s']+r['execution_s'])
            write(dest/'proof.json',entry)
            assert not issues and len(rp.history)==rp.ix,entry
    finally:
        if display is not None:close(display)
        gc.collect()

def certify():
    import eval182 as e
    assert (P/'passed.json').is_file() and (e.D/'pause').exists()
    ALT.mkdir(exist_ok=True)
    procs=[];history=[]
    try:
        e.idle()
        for t in range(1,5):
            for i,card in enumerate([5,6]):
                ex=e.environment(card);ex.update(SIM_TWIN_TASK=e.TASKS[t],RPENT_RAY_SPP='32')
                procs.append(e.launch(False,[e.AP,'-Bu',__file__,t,i],ex,ALT/f'{t}-{i}.log'))
                time.sleep(.7)
        since=time.time()
        while any(p.poll() is None for p in procs):
            info=e.base.resources();history.append(info['gpu'])
            if (A/'hold.frames').exists() or time.time()-since>1200 or max(g[1]for g in info['gpu'])>76300:break
            time.sleep(5)
    finally:
        for p in procs:e.end(p)
    records=[read(f)for f in sorted(ALT.glob('*/*/*/proof.json'))]
    passed=[]
    for t in range(1,5):
        rows=[q for q in records if q['task']==t]
        if len(rows)!=8 or any(q['disagreement'] for q in rows):continue
        if any(p.returncode for p in procs[2*t-2:2*t]):continue
        if sum(q['new']for q in rows)<sum(q['old']for q in rows):passed.append(t)
    doc=dict(allow=passed,records=records,workers=[p.returncode for p in procs],
             peaks=[max((h[i][1]for h in history),default=0)for i in (0,1)])
    e.save(A/'branch-pass.json',doc)
    print('replay',len(records),'same+faster',passed,flush=True)
if __name__=='__main__':
    resource.setrlimit(resource.RLIMIT_CORE,(0,resource.getrlimit(resource.RLIMIT_CORE)[1]))
    try:run(*map(int,sys.argv[1:]));sys.stdout.flush();os._exit(0)
    except Exception:traceback.print_exc();os._exit(1)
