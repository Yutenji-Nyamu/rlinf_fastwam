"""Run native target replay and whole-chunk batched conversion on frozen X-GAR autonomous tapes."""
import os,sys,time,subprocess,json,traceback,contextlib,fcntl
from pathlib import Path
D=Path(__file__).resolve().parent
M=D.parents[1]
H=M.parent/'handoff182'
F=H/'poolplus186/full/x186/eval/step-050000/scores'
sys.path[:0]=list(map(str,(M/'x186',M/'recovery185',M/'baseline183',H/'x186/eesmooth186')))
from semantic186 import save,read,digest
out=D/'once'
def work(i,n):
    import numpy as np
    import xremedy186_pack as pack
    os.nice(13)
    pack.init()
    import eesmooth186 as ee
    arms=ee.arm183.load(H/'x185/kinematics.npz')
    rows=[(t,r['seed']) for j in range(48) for t in range(5) for r in [read(F/f'core-{t}.json')['rows'][j]]]
    for t,s in rows[i::n]:
        dst=out/f'{t}-{s}.json'
        if dst.exists():continue
        src=F/'autonomous'/str(t)/'5'/str(s)
        ref=read(src/'result.json')
        with np.load(src/'tape.npz')as data:
            st,a,w=data['states'],data['commands'],data['world']
        assert digest(a)==ref['hashes']['commands'] and digest(st)==ref['hashes']['states']
        assert st.shape[0]==len(a)+1 and a.shape[1]==16
        row=pack.sim.bank(t)['by_seed'][str(s)]
        os.environ['SIM_TWIN_TASK']=pack.sim.tasks[t]
        assert ref['text']==row['text'] and not ref['reactive']
        result=dict(t=t,seed=s,steps=len(a),ok=ref['success'],stable=ref['stable'],exec_s=ref['execution_s'])
        start=time.perf_counter()
        q=ee.convert(arms,st[0,:14],a.reshape(-1,2,8),True)
        q[:,[6,13]]=a[:,[7,15]]
        result['ik_s']=time.perf_counter()-start
        js=st[1:,:14].astype(float)
        assert np.isfinite(q).all()
        k=[0,1,2,3,4,5,7,8,9,10,11,12]
        result['median_joint_deg']=float(np.median(abs(js[:,k]-q[:,k]))*180/np.pi)
        for name,action in [('once',q),('logged',js)]:
            start=time.perf_counter()
            with open(os.devnull,'w')as log,contextlib.redirect_stdout(log):
                z,rec=pack.replay(t,s,row,a[:0],action,{},strict=False)
            rec['phys_s']=time.perf_counter()-start
            j=min(rec['n'],40)
            rec['drift40_mm']=float(np.max(np.linalg.norm(w[:j+1]-z['w'][:j+1,:-2],axis=-1))*1000)
            result[name]=rec
        save(dst,result)
        print(t,s,len(a),result['ok'],result['once']['ok'],result['logged']['ok'],flush=True)
def run(n):
    from cpu import AP,B,cfg
    env=dict(cfg,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    assert env['CUDA_VISIBLE_DEVICES']==''and env['VK_DRIVER_FILES']=='/dev/null'
    out.mkdir(exist_ok=True)
    with (out/'lock').open('a+')as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ps=[]
        for i in range(n):
            with (out/f'cpu{i}.log').open('w')as log:
                ps.append(subprocess.Popen([AP,'-Bu',str(Path(__file__).resolve()),str(i),str(n)],
                    env=env,cwd=B/'rpent',stdout=log,stderr=log,stdin=subprocess.DEVNULL))
        print([x.pid for x in ps],flush=True)
        print([x.wait() for x in ps],flush=True)
if __name__=='__main__':
    if len(sys.argv)==2:run(int(sys.argv[1]))
    else:
        try:work(*map(int,sys.argv[1:]));os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
