"""Counterfactual dense EE tracking. Fixed native outputs, CPU physics, independent receipts."""
from semantic186 import H, M, read, save, panel, digest
from pathlib import Path
import os, sys, subprocess, time, contextlib, traceback

OUT=H/'x186/servo'
def work(rank,n):
    import numpy as np
    import arm183
    import rebuild as sim
    from sim_cpu79 import prepare_physics
    os.nice(10)
    prepare_physics()
    sim.init()
    arms=arm183.load(H/'x185/kinematics.npz')
    for i in range(48):
        for t,b in enumerate(panel()):
            if (5*i+t)%n!=rank:continue
            s=b['cases'][i][0]
            dest=OUT/f'{t}-{s}.json'
            path=H/'native186/scores'/str(t)/'5'/str(s)
            if dest.exists() or not (path/'result.json').exists():continue
            ref=read(path/'result.json')
            os.environ['SIM_TWIN_TASK']=sim.tasks[t]
            row=sim.bank(t)['by_seed'][str(s)]
            assert ref['scenes']==b['bank_sha256'] and ref['text']==row['text']
            with np.load(path/'tape.npz') as z:
                state,w,a=z['states'],z['world'],z['commands']
            assert digest(a)==ref['hashes']['commands'] and a.shape==(ref['steps'],16)
            w=np.concatenate((w,state[:,None,26:29],state[:,None,33:36]),1)
            start=time.monotonic()
            cmd,err=arm183.project(arms,state[0,:14],a.reshape(-1,2,8),pad=0.)
            ik=time.monotonic()-start
            with open(os.devnull,'w')as log,contextlib.redirect_stdout(log):
                r,data,_=sim.replay(t,s,row,cmd,0,w)
            assert r['error']<1e-5
            rec=dict(t=t,seed=s,steps=len(cmd),orig=ref['success'],orig_stable=ref['stable'],
                     original_s=ref['execution_s'],seconds=time.monotonic()-start,ik_s=ik,
                     ik95mm=float(1000*np.quantile(err[...,0],.95)),ok=r['ok'],stable=r['stable'],n=r['n'],
                     object30mm=float(np.linalg.norm(data['w'][30,0]-w[30,0])*1000))
            save(dest,rec)
            print(rec,flush=True)

if __name__=='__main__':
    n=10
    if len(sys.argv)==2:
        try:work(int(sys.argv[1]),n)
        except BaseException:
            traceback.print_exc()
            os._exit(1)
        os._exit(0)
    from cpu import AP,B,cfg
    OUT.mkdir(exist_ok=True)
    env=dict(cfg,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
    procs=[subprocess.Popen([AP,'-Bu',str(Path(__file__).resolve()),str(r)],cwd=B/'rpent',env=env)for r in range(n)]
    assert not any([p.wait()for p in procs])
