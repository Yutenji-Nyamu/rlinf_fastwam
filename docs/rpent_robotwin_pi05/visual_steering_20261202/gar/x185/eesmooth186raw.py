"""Only the time of clipping X-VLA's raw gripper command changes vs batch."""
import os,sys,subprocess,time,contextlib,traceback
from pathlib import Path
import numpy as np
from eesmooth186 import H,read,save,panel,digest,convert,arm183,OUT
RAW=OUT/'raw'

def work(rank,n):
    import rebuild as sim
    from sim_cpu79 import prepare_physics
    os.nice(10)
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['VK_DRIVER_FILES']=='/dev/null'
    prepare_physics()
    sim.init()
    arms=arm183.load(H/'x185/kinematics.npz')
    for i in range(48):
        for t,b in enumerate(panel()):
            if (5*i+t)%n!=rank:continue
            s=b['cases'][i][0]
            dest=RAW/f'{t}-{s}.json'
            if dest.exists():continue
            path=H/'native186/scores'/str(t)/'5'/str(s)
            ref=read(path/'result.json')
            os.environ['SIM_TWIN_TASK']=sim.tasks[t]
            row=sim.bank(t)['by_seed'][str(s)]
            assert ref['scenes']==b['bank_sha256'] and ref['text']==row['text']
            with np.load(path/'tape.npz') as z:
                state,w,a=z['states'],z['world'],z['commands']
            assert digest(a)==ref['hashes']['commands'] and a.shape==(ref['steps'],16)
            w=np.concatenate((w,state[:,None,26:29],state[:,None,33:36]),1)
            start=time.perf_counter()
            cmd=convert(arms,state[0,:14],a.reshape(-1,2,8),True)
            clipped=digest(cmd)
            cmd[:,[6,13]]=a[:,[7,15]]
            ik_s=time.perf_counter()-start
            assert np.isin(a[:,[7,15]],[-1.,1.]).all()
            before=time.perf_counter()
            with open(os.devnull,'w')as log,contextlib.redirect_stdout(log):
                rec,_,_=sim.replay(t,s,row,cmd,0,w)
            assert rec['error']<1e-5
            rec.update(t=t,seed=s,ik_s=ik_s,physics_s=time.perf_counter()-before,
                       qpos_sha256=digest(cmd),clipped_sha256=clipped)
            save(dest,rec)
            print(t,s,rec['n'],rec['ok'],rec['stable'],round(rec['physics_s'],2),flush=True)

if __name__=='__main__':
    n=int(sys.argv[1]) if len(sys.argv)>1 else 16
    if len(sys.argv)==3:
        try:work(int(sys.argv[2]),n)
        except BaseException:
            traceback.print_exc()
            os._exit(1)
        os._exit(0)
    RAW.mkdir(exist_ok=True,parents=True)
    pids=[]
    for i in range(n):
        with (RAW/f'worker{i}.log').open('a') as f:
            pids.append(subprocess.Popen([sys.executable,'-Bu',str(Path(__file__).resolve()),str(n),str(i)],
                                          stdin=subprocess.DEVNULL,stdout=f,stderr=f))
    print([p.pid for p in pids],flush=True)
    codes=[p.wait() for p in pids]
    print(codes,flush=True)
    assert not any(codes)
