"""Last unsolved numerical-IK scene. Preserve its first 16 controls, retarget expert endpoints."""
from pathlib import Path
import sys,os,traceback,contextlib,subprocess
import semantic186 as sem
OUT=sem.H/'xremedy186'
def run():
    import numpy as np
    import rebuild as sim
    import arm183
    import teacher
    from sim_cpu79 import prepare_physics
    sem.np=np;sem.sim=sim
    os.nice(12);prepare_physics();sim.init()
    t,s=4,537
    os.environ['SIM_TWIN_TASK']=sim.tasks[t]
    path=sem.H/'native186/scores/4/5/537'
    meta=sem.read(path/'result.json')
    bank=sim.bank(t);row=bank['by_seed']['537']
    assert meta['scenes']==bank['sha256'] and meta['seed']==s and meta['text']==row['text']
    with np.load(path/'tape.npz')as f:u,st,w=(f[k]for k in ('commands','states','world'))
    for k,x in [('commands',u),('states',st),('world',w)]:assert sim.digest(x)==meta['hashes'][k]
    prior=sem.read(OUT/'direct/4-537.json')
    assert prior['status']=='no_verified_branch' and prior['source']==sim.digest(u)
    arms=arm183.load(sem.H/'x185/kinematics.npz')
    ctrl,_=arm183.project(arms,st[0,:14],u.reshape(-1,2,8),pad=0.)
    ref=np.concatenate([w,st[:,None,26:29],st[:,None,33:36]],1)
    r,base,_=sim.replay(t,s,row,ctrl,0,ref)
    assert not r['ok'] and r==prior['control']
    ep=sim.make(t,s,row['episode_info'])
    try:links=[sim.Arm(ep.task.robot,h)for h in ('left','right')]
    finally:sim.close(ep)
    dest=OUT/'scan/4-537'
    record=dict(t=t,seed=s,source=sim.digest(u),trials=[])
    def play(mode,teacher_seed,cut,z):
        assert cut==16 and np.array_equal(z[:cut],ctrl[:cut])
        rec,tr,axis=sim.replay(t,s,row,z,cut,base['w'],True)
        assert rec['error']==0 and np.array_equal(tr['q'][:cut+1],base['q'][:cut+1])
        rec.update(method=mode,teacher=teacher_seed,cut=cut,vs_native_mm=float(abs(tr['w'][:cut+1]-ref[:cut+1]).max()*1000))
        if rec['ok'] and rec['stable']:
            check,test,_=sim.replay(t,s,row,tr['act'],cut,base['w'])
            if check['ok'] and check['stable'] and all(np.array_equal(test[k],tr[k])for k in tr):
                rec.update(verified=True,sha=sim.digest(tr['act']))
                np.savez_compressed(dest.with_suffix('.npz'),**tr)
        record['trials'].append(rec)
        sem.save(dest.with_suffix('.json'),record)
        print(rec,file=sys.__stdout__,flush=True)
        return rec,tr,axis
    for mode,idx,cut,z in teacher.scan(ctrl,base['w'],row,links):
        rec,tr,axis=play(mode,idx,cut,z)
        if rec.get('verified'):return
        for name,p,at,seq in sim.align(t,row,tr['act'],tr['q'],tr['w'],axis,links):
            if at>cut and play(name,idx,cut,seq)[0].get('verified'):return
if __name__=='__main__':
    if len(sys.argv)==1:
        from cpu import AP,B,cfg
        env=dict(cfg,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
        assert env['CUDA_VISIBLE_DEVICES']=='' and env['VK_DRIVER_FILES']=='/dev/null'
        (OUT/'scan').mkdir(exist_ok=True)
        print(subprocess.call([AP,'-Bu',str(Path(__file__).resolve()),'cpu'],cwd=B/'rpent',env=env))
    else:
        try:
            with open(os.devnull,'w')as log,contextlib.redirect_stdout(log):run()
            os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
