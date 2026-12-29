"""CPU reconstruction of the native X joint-target prefix, then a pi-180k suffix.
Run beside semantic186.py with the recovery185 environment. No official replay is replaced.
"""
from pathlib import Path
import os, sys, traceback, subprocess, contextlib
import semantic186 as sem

CASES = [(2,71,99),(2,101,101),(3,340,72),(3,108,82)]
OUT = sem.H/'xresume186'


def run(t,s,alarm):
    import numpy as np
    import rebuild as sim
    from sim_cpu79 import prepare_physics
    os.nice(10)
    prepare_physics()
    sim.init()
    os.environ['SIM_TWIN_TASK'] = sim.tasks[t]
    p = sem.H/'native186/scores'/str(t)/'5'/str(s)
    m = sem.read(p/'result.json')
    bank = sim.bank(t)
    row = bank['by_seed'][str(s)]
    assert m['task']==sim.tasks[t] and s==m['seed'] and not m['success'] and m['space']=='ee'
    assert m['scenes']==bank['sha256'] and m['text']==row['text']
    with np.load(p/'tape.npz') as f:
        u,st,world=(f[k] for k in ['commands','states','world'])
    for k,x in zip(('commands','states','world'),(u,st,world)):
        assert sim.digest(x)==m['hashes'][k]
    a = st[1:,:14].astype(float)
    w = np.concatenate([world,st[:,None,26:29],st[:,None,33:36]],1)
    pi = sem.read(sim.folder(t,s)/'result.json')
    assert pi['success'] and pi['scenes']==m['scenes'] and pi['text']==m['text']
    b,q,wb = sim.tape(t,s)
    assert abs(w[0]-wb[0]).max()<1e-5 and w[0,0,0]<0
    close = int(np.flatnonzero(st[:,6]<.5)[0])
    donor_close = int(np.flatnonzero(q[:,6]<.5)[0])
    record = dict(t=t,seed=s,alarm=alarm,close=close,donor_close=donor_close,
                  source=m['hashes']['states'],donor=sim.digest(b),trials=[])
    key = f'{t}-{s}'
    if os.environ.get('XRESUME_CONTROL') == '1':
        key += '-control'
    def play(label,cmd,cut):
        assert np.array_equal(cmd[:cut],a[:cut])
        r,tr,_ = sim.replay(t,s,row,cmd,cut,w)
        z = tr['w'][:cut+1]
        assert len(z)==cut+1
        diff = abs(z-w[:cut+1])
        details = dict(mode=label,cut=cut,**r,
            object_drift_mm=round(float(diff[:,:-2].max())*1000,6),
            tcp_drift_mm=round(float(diff[:,-2:].max())*1000,6),
            command_hash=sim.digest(tr['act']),prefix_hash=sim.digest(cmd[:cut]),
            max_q_error=float(abs(tr['q'][:cut+1]-st[:cut+1,:14]).max()),
            max_lift_mm=(1000*(tr['w'][:,:-2,2]-tr['w'][0,:-2,2]).max(0)).astype(float).round(2).tolist())
        details['prefix_matches'] = r['error'] < 1e-5 and details['max_q_error'] < 1e-5
        record['trials'].append(details)
        sem.save(OUT/(key+'.json'),record)
        if r['ok'] and r['stable']:
            np.savez_compressed(OUT/(key+'-'+label+'.npz'),**tr)
        print(t,s,details,file=sys.__stdout__,flush=True)

    if os.environ.get('XRESUME_CONTROL') == '1':
        play('control',a,alarm)
        return
    # At the observed signal and two pre-contact positions. Use the 185 half-cosine bridge.
    for label,cut,offset in [('alarm',alarm,alarm),('early',close-19,donor_close-19),
                             ('early28',close-28,donor_close-28)]:
        assert cut>0 and offset>0
        bridge = sim.ramp(np.arange(1,19)/18)[:,None]
        suffix = b[offset:].astype(float).copy()
        suffix[:18] = a[cut:cut+18]*(1-bridge)+suffix[:18]*bridge
        cmd = np.vstack((a[:cut],suffix))
        play(label,cmd,cut)


if __name__=='__main__':
    if len(sys.argv)==1:
        from cpu import AP,B,cfg
        env = dict(cfg,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
        env['XRESUME_CONTROL'] = os.environ.get('XRESUME_CONTROL','0')
        assert env['CUDA_VISIBLE_DEVICES']=='' and env['VK_DRIVER_FILES']=='/dev/null'
        workers = [subprocess.Popen([AP,'-Bu',str(Path(__file__).resolve()),str(i)],
                    cwd=B/'rpent',env=env) for i in range(len(CASES))]
        codes = [x.wait() for x in workers]
        sys.exit(int(any(codes)))
    try:
        with open(os.devnull,'w') as log,contextlib.redirect_stdout(log):
            run(*CASES[int(sys.argv[1])])
        os._exit(0)
    except BaseException:
        traceback.print_exc()
        os._exit(1)
