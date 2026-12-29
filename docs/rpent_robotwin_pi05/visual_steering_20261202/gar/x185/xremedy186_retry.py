"""CPU-IK arm only. Retry exhausted teacher branches without changing their failed prefixes."""
from pathlib import Path
import os, sys, traceback, contextlib, subprocess
import semantic186 as sem
OUT=sem.H/'xremedy186'
def run(key):
    import numpy as np
    import rebuild as sim
    import arm183
    from sim_cpu79 import prepare_physics
    sem.np=np;sem.sim=sim
    os.nice(12);prepare_physics();sim.init()
    t,s=map(int,key.split('-'))
    os.environ['SIM_TWIN_TASK']=sim.tasks[t]
    src=sem.H/'native186/scores'/str(t)/'5'/str(s)
    meta=sem.read(src/'result.json')
    bank=sim.bank(t);row=bank['by_seed'][str(s)]
    assert meta['scenes']==bank['sha256'] and meta['seed']==s and meta['text']==row['text']
    with np.load(src/'tape.npz')as f:u,st,w=(f[k]for k in ('commands','states','world'))
    log=sem.read(OUT/'direct'/(key+'.json'))
    assert log['status']=='no_verified_branch' and log['source']==sim.digest(u)==meta['hashes']['commands']
    for k,x in [('states',st),('world',w)]:assert sim.digest(x)==meta['hashes'][k]
    arms=arm183.load(sem.H/'x185/kinematics.npz')
    ctrl,_=arm183.project(arms,st[0,:14],u.reshape(-1,2,8),pad=0.)
    ref=np.concatenate([w,st[:,None,26:29],st[:,None,33:36]],1)
    r,base,_=sim.replay(t,s,row,ctrl,0,ref)
    assert r==log['control'] and not r['ok']
    record=dict(seed=s,t=t,source=log['source'],trials=[])
    dest=OUT/'retry'/key
    srcs=[]
    primary,folder=sem.find(t,s)
    for k,ch in [(180000,5),(177500,5),(200000,5),(177500,7),(177500,8),(177500,6)]:
        path=sim.folder(t,s,k,ch)
        if path.exists() and sem.read(path/'result.json')['success']:srcs.append((f'pi{k}-{ch}',path))
    srcs.sort(key=lambda e:e[0]==primary)
    for cut,off in [(27,27),(26,16),(16,16)]:
        for kind,path in srcs:
            a,q,y=sem.source(t,s,row,bank['sha256'],kind,path)
            smooth=sim.bridge(base['q'][cut].astype(float),a[off],18)
            cmd=np.vstack([ctrl[:cut],smooth,a[off+1:]])
            assert np.array_equal(cmd[:cut],ctrl[:cut])
            rec,tr,_=sim.replay(t,s,row,cmd,cut,base['w'])
            assert np.array_equal(base['q'][:cut+1],tr['q'][:cut+1]) and rec['error']==0
            rec.update(cut=cut,offset=off,teacher=kind,vs_native_mm=float(abs(ref[:cut+1]-tr['w'][:cut+1]).max()*1000))
            record['trials'].append(rec)
            if rec['ok'] and rec['stable']:
                rep,check,_=sim.replay(t,s,row,tr['act'],cut,base['w'])
                if rep['ok'] and rep['stable'] and all(np.array_equal(tr[k],check[k])for k in tr):
                    np.savez_compressed(dest.with_suffix('.npz'),**tr)
                    rec.update(verified=True,sha=sim.digest(tr['act']))
            sem.save(dest.with_suffix('.json'),record)
            print(key,rec,file=sys.__stdout__,flush=True)
            if rec.get('verified'):return
if __name__=='__main__':
    if len(sys.argv)==1:
        from cpu import AP,B,cfg
        env=dict(cfg,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
        assert env['CUDA_VISIBLE_DEVICES']=='' and env['VK_DRIVER_FILES']=='/dev/null'
        (OUT/'retry').mkdir(exist_ok=True)
        files=[p.stem for p in (OUT/'direct').glob('*.json') if sem.read(p)['status']=='no_verified_branch']
        ps=[subprocess.Popen([AP,'-Bu',str(Path(__file__).resolve()),k],cwd=B/'rpent',env=env)for k in files]
        print([p.wait()for p in ps],flush=True)
    else:
        try:
            with open(os.devnull,'w')as log,contextlib.redirect_stdout(log):run(sys.argv[1])
            os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
