"""Replay second-choice sources in separate processes and directories, keeping the 240 originals."""
import argparse
import contextlib
import os
from pathlib import Path
import subprocess
import sys
import traceback
from unittest.mock import patch

import semantic186 as sem

OUT = sem.H/'semrepair186'
DEFAULT = [(0,877),(4,564)]


def options(t,s,name):
    for tag,base in [('native181',sem.M/'multi181/tasks'),('native_mid182',sem.H/'mid182/native')]:
        yield tag,base/name/'episodes'/f'seed-{s}'
    for key in ['scores','autonomous']:
        yield 'mid100000_'+key,sem.H/'mid182'/key/'100000'/str(t)/'5'/str(s)
    for k,ch in [(180000,5),(177500,5),(200000,5),(177500,7),(177500,8),(177500,6)]:
        yield f'pi{k}-{ch}',sem.H/'joint/scores'/str(k)/str(t)/str(ch)/str(s)
    yield 'native_x_qtarget',sem.H/'native186/scores'/str(t)/'5'/str(s)


def load_native(t,s,row,sha,path):
    np,sim = sem.np,sem.sim
    r = sem.read(path/'result.json')
    assert r['task']==sim.tasks[t] and r['seed']==s and r['success']
    assert r['language']==row['text'] and r['sha256']==sha
    with np.load(path/'rollout.npz') as z:
        act,states,chunks = (z[key] for key in ('issued14','state','proposals'))
    n = r['steps']
    assert n>0 and act.shape==(n,14) and states.shape==(n,40)
    assert chunks.shape==((n+49)//50,50,14) and np.array_equal(chunks.reshape(-1,14)[:n],act)
    assert np.isfinite(act).all() and np.isfinite(states).all()
    # 181 recorded post-command states only. Borrow the verified initial state, never actions.
    ref = sem.read(sim.folder(t,s)/'result.json')
    assert ref['scenes']==sha and ref['text']==row['text']
    _,q,w = sim.tape(t,s)
    return (act,np.vstack((q[0],states[:,:14])),w[:1]),states


def retry(t,s,p,arms):
    np,sim = sem.np,sem.sim
    os.environ['SIM_TWIN_TASK'] = sim.tasks[t]
    sha = p['bank_sha256']
    b = sim.bank(t)
    assert sha==b['sha256'] and p['task']==sim.tasks[t] and s in b['seeds']
    row = b['by_seed'][str(s)]
    folder = OUT/f'{t}-{s}'
    prior = sem.OUT/f'{t}-{s}.json'
    old = sem.read(prior) if prior.is_file() else {}
    if old.get('status')=='qualified':
        print('already qualified',t,s,file=sys.__stdout__,flush=True)
        return
    seen = {old.get('source_hash')}
    attempts = []
    result = dict(t=t,seed=s,task=p['task'],scenes=sha,status='no_qualified_alternative',trials={})
    for mode,path in options(t,s,p['task']):
        if not (path/'result.json').is_file():continue
        entry = dict(source=mode)
        attempts.append(entry)
        try:
            if not sem.read(path/'result.json')['success']:
                entry['status']='prior_failure'
                continue
            states = None
            if mode in ('native181','native_mid182'):
                data,states = load_native(t,s,row,sha,path)
            else:
                data = sem.source(t,s,row,sha,mode,path)
            h = entry['source_hash'] = sem.digest(data[0])
            if h in seen:
                entry['status']='duplicate'
                continue
            seen.add(h)
            raw_replay = sim.replay
            def replay(task,seed,scene,cmd,cut,w):
                r,tr,axis = raw_replay(task,seed,scene,cmd,cut,w)
                if states is not None and cmd is data[0]:
                    n = r['n']
                    tcp = states[:n,[26,27,28,33,34,35]].reshape(n,2,3)
                    r.update(q_max_abs=float(abs(tr['q'][1:]-states[:n,:14]).max()),
                             tcp_max_abs=float(abs(tr['w'][1:,-2:]-tcp).max()),
                             reference_steps=len(states),reset_reference='pi180000-5')
                return r,tr,axis
            with patch.object(sem,'find',return_value=(mode,path)),patch.object(sem,'source',return_value=data),patch.object(sim,'replay',replay):
                record = sem.run_case(t,s,sha,arms)
            sem.save(folder/(mode+'.json'),record)
            entry['status']=record['status']
            print(t,s,mode,entry['status'],record['trials']['original'],file=sys.__stdout__,flush=True)
            if record['status']=='qualified':
                result=record
                break
        except Exception as exc:
            traceback.print_exc()
            entry.update(status='error',error=repr(exc))
    result.update(original_status=old.get('status','missing'),attempts=attempts)
    sem.save(folder/'result.json',result)
    print('semrepair186',t,s,result['status'],result.get('chosen'),attempts,file=sys.__stdout__,flush=True)


def worker(t,s,p):
    import numpy as np
    import rebuild as sim
    import arm183
    from scipy.spatial.transform import Rotation,Slerp
    from sim_cpu79 import prepare_physics
    sem.np,sem.sim,sem.arm183,sem.Rotation,sem.Slerp = np,sim,arm183,Rotation,Slerp
    os.nice(10)
    prepare_physics()
    sim.init()
    arms = arm183.load(sem.H/'x185/kinematics.npz')
    with open(os.devnull,'w') as log,contextlib.redirect_stdout(log):
        retry(t,s,p,arms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',nargs=2,type=int,action='append',metavar=('TASK','SEED'))
    parser.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--inventory',action='store_true')
    args = parser.parse_args()
    scenes = args.case or DEFAULT
    panel = sem.panel()
    assert __debug__ and len(set(map(tuple,scenes)))==len(scenes)
    for t,s in scenes:
        assert 0<=t<5 and s in [c[0] for c in panel[t]['cases']]
        if args.inventory:
            print(t,s,[m for m,p in options(t,s,panel[t]['task'])
                       if (p/'result.json').is_file() and sem.read(p/'result.json')['success']])
    if args.inventory:return 0
    if args.worker:
        try:
            assert len(scenes)==1
            worker(t,s,panel[t])
            os._exit(0)
        except BaseException:
            traceback.print_exc()
            os._exit(1)
    from cpu import AP,B,cfg
    env = dict(cfg,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
    codes=[]
    for i in range(0,len(scenes),2):
        procs=[subprocess.Popen([AP,'-Bu',str(Path(__file__).resolve()),'--case',str(t),str(s),'--worker'],
                                cwd=B/'rpent',env=env) for t,s in scenes[i:i+2]]
        codes.extend(p.wait() for p in procs)
    return int(any(codes))


if __name__=='__main__':
    sys.exit(main())
