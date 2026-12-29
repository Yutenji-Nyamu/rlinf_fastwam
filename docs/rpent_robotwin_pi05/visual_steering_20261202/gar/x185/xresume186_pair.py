"""Check CPU closed-loop candidates against the unedited CPU command-prefix replay."""
from pathlib import Path
import os, sys, traceback, subprocess, contextlib
import xresume186 as study

sem, OUT = study.sem, study.OUT


def run(t, s, alarm):
    import numpy as np
    import rebuild as sim
    from sim_cpu79 import prepare_physics
    os.nice(10)
    prepare_physics()
    sim.init()
    os.environ['SIM_TWIN_TASK'] = sim.tasks[t]
    src = sem.H/'native186/scores'/str(t)/'5'/str(s)
    data = sem.read(src/'result.json')
    with np.load(src/'tape.npz') as arr:
        st,world = arr['states'],arr['world']
    assert sim.digest(st)==data['hashes']['states'] and sim.digest(world)==data['hashes']['world']
    q = st[1:alarm+1,:14].astype(float)
    w = np.concatenate([world,st[:,None,26:29],st[:,None,33:36]],1)
    bank = sim.bank(t)
    row = bank['by_seed'][str(s)]
    assert data['scenes']==bank['sha256'] and data['text']==row['text']
    r,trace,_ = sim.replay(t,s,row,q,alarm,w)
    assert r['n']==alarm
    checks=[]
    key = f'{t}-{s}'
    for base in [OUT,OUT/'200000-5',OUT/'177500-7']:
        path=base/(key+'.json')
        if not path.is_file():
            continue
        for hit in sem.read(path)['trials']:
            cut=hit['cut']
            assert cut<=alarm and sim.digest(q[:cut])==hit['prefix_hash']
            if not hit['stable']:
                continue
            with np.load(base/(key+'-'+hit['mode']+'.npz')) as twin:
                assert sim.digest(twin['act'])==hit['command_hash']
                err=max(float(abs(twin[k][:cut+1]-trace[k][:cut+1]).max()) for k in ['q','w'])
            checks.append(dict(donor='180000-5' if base==OUT else base.name,mode=hit['mode'],
                               cut=cut,paired_cpu_max_abs=err))
    result=dict(t=t,seed=s,control_original_drift=r['error'],checks=checks)
    sem.save(OUT/'pairs'/(key+'.json'),result)
    print(result,file=sys.__stdout__,flush=True)


if __name__=='__main__':
    if len(sys.argv)==1:
        from cpu import AP,B,cfg
        env = dict(cfg,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
        assert env['CUDA_VISIBLE_DEVICES']=='' and env['VK_DRIVER_FILES']=='/dev/null'
        workers = [subprocess.Popen([AP,'-Bu',str(Path(__file__).resolve()),str(i)],
                    cwd=B/'rpent',env=env) for i in range(len(study.CASES))]
        codes = [x.wait() for x in workers]
        sys.exit(int(any(codes)))
    try:
        with open(os.devnull,'w') as log,contextlib.redirect_stdout(log):
            run(*study.CASES[int(sys.argv[1])])
        os._exit(0)
    except BaseException:
        traceback.print_exc()
        os._exit(1)
