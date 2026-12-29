"""CPU physics: same-scene privileged EE waypoints and independent deletions.

Deploy beside review146/five182, recovery185 and baseline183 in review146/x186.
python -Bu semantic186.py --inventory
python -Bu semantic186.py --jobs 5 --limit 1
python -Bu semantic186.py --jobs 8
"""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from collections import Counter

HERE = Path(__file__).resolve().parent
M = HERE.parent
H = M.parent/'handoff182'
OUT = H/'semantic186'
sys.path[:0] = [str(M/'recovery185'),str(M/'five182'),str(M/'baseline183')]
KIND = ('xyz','rot6d','opening')
SIDES = ('left','right')
read = lambda p: json.loads(p.read_bytes())
digest = lambda a: hashlib.sha256(a.tobytes()).hexdigest()


def save(path,record):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix('.tmp-'+str(os.getpid()))
    tmp.write_text(json.dumps(record,allow_nan=False))
    tmp.replace(path)


def panel():
    panel = read(M/'native186/native48.json')['tasks']
    assert len(panel)==5 and all(len(set(c[0] for c in p['cases']))==48 for p in panel)
    return panel


def find(t,s):
    # Stable 185 interventions are preferred to a 182 alternate policy.
    rec = H/'recovery185/frames'/f'repair185-{t}-{s}'
    if (rec/'pass.json').exists() and (rec/'execution.npz').exists():
        return 'repair185',rec
    for k,ch in ((180000,5),(177500,5),(200000,5),(177500,7),(177500,8),(177500,6)):
        p = H/'joint/scores'/str(k)/str(t)/str(ch)/str(s)
        if (p/'tape.npz').exists() and read(p/'result.json')['success']:
            return f'pi{k}-{ch}',p
    p = H/'native186/scores'/str(t)/'5'/str(s)
    if (p/'tape.npz').exists() and (p/'result.json').exists():
        r = read(p/'result.json')
        if r['success'] and r['stable']:
            return 'native_x_qtarget',p
    return 'missing',None


def source(t,s,row,sha,mode,path):
    if mode=='repair185':
        m = read(path/'pass.json')
        assert m['params']==row['episode_info'] and m['stable'] and m['success'] and m['t']==t
        with np.load(path/'execution.npz') as z:
            a,q,w = (z[k] for k in ('act','q','w'))
        assert digest(a)==m['control']
    else:
        m = read(path/'result.json')
        assert m['success'] and m['scenes']==sha and m['task']==sim.tasks[t] and not m['errors']
        with np.load(path/'tape.npz') as z:
            a,x,w = (z[k] for k in ('commands','states','world'))
        for key,z in zip(('commands','states','world'),(a,x,w)):
            assert digest(z)==m['hashes'][key]
        q = x[:,:14]
        w = np.concatenate([w,x[:,None,26:29],x[:,None,33:36]],axis=1)
        if mode=='native_x_qtarget':
            # CPU cannot use the GPU-native planner. Revalidate actual joint targets first.
            a = q[1:]
    assert m['seed']==s and m['text']==row['text'] and len(q)==len(w)==len(a)+1
    assert a.shape==(len(a),14) and np.isfinite(a).all() and np.isfinite(q).all()
    return a,q,w


def marks(q,t):
    # Each (hand, field, 1-based time) is an independently removable constraint.
    out = {}
    for name,k,col in sim.events(q,t):
        side = col//7
        if col%7==6:
            out[side,2,k] = name
        else:
            out[side,0,k] = out[side,1,k] = name
            if name in ('grasp_pose','release_pose'):
                out[side,2,k] = 'before_'+name[:-5]
    for side in (0,1):
        for field in (0,1):
            out.setdefault((side,field,len(q)-1),'finish')
    return out


def interp(route,marks):
    # Only reset and selected entries are read. After the final point hold that field.
    pred = np.empty_like(route)
    for side in (0,1):
        for field,sl in enumerate((slice(0,3),slice(3,7),slice(7,8))):
            ks = np.array([0]+sorted(k for h,f,k in marks if h==side and f==field))
            x = route[ks,side,sl]
            u = np.minimum(np.arange(len(route)),ks[-1])
            if len(ks)==1:
                y = x[0]
            elif field==1:
                rotation = Rotation.from_quat(np.roll(x,-1,axis=-1))
                y = np.roll(Slerp(ks,rotation)(u).as_quat(),1,axis=-1)
            else:
                y = np.stack([np.interp(u,ks,c) for c in x.T],axis=-1)
            pred[:,side,sl] = y
    return pred


def supplement(route,marks,tol):
    # Privileged timing support. Split every offending span at its own worst frame.
    out = marks.copy()
    while True:
        y = interp(route,out)
        dot = np.abs((route[...,3:7]*y[...,3:7]).sum(-1))
        err = np.stack([np.linalg.norm(route[...,:3]-y[...,:3],axis=-1)/tol[0],
                        2*np.arccos(dot.clip(0,1))/tol[1],
                        np.abs(route[...,7]-y[...,7])/tol[2]],-1)
        n = len(out)
        for side in (0,1):
            for j in range(3):
                edges = [0]+sorted(k for h,f,k in out if h==side and f==j)+[len(route)]
                for lo,hi in zip(edges,edges[1:]):
                    if lo+1>=hi:continue
                    e = err[lo+1:hi,side,j]
                    if e.max()>1:
                        out[side,j,int(lo+1+e.argmax())] = 'support'
        if len(out)==n:
            return out


def describe(route,anchors):
    points = []
    for (side,field,k),name in sorted(anchors.items(),key=lambda z:z[0][::-1]):
        v = route[k,side]
        # X uses scipy's xyzw interpretation of the RT2 wxyz slots in its 6D codec.
        r = Rotation.from_quat(v[3:7]).as_matrix()[:,:2].reshape(6)
        values = (v[:3],r,v[7:])[field]
        points.append(dict(arm=SIDES[side],step=k,kind=KIND[field],event=name,value=values.tolist()))
    return points


def deletions(anchors):
    # Compare the same first grasp across xyz, orientation and jaw ablations.
    hits = sorted((k,h) for (h,f,k),name in anchors.items() if name=='grasp_pose' and f==0)
    if not hits:return
    k,side = hits[0]
    close = next((j for j in sorted(i for (h,f,i),name in anchors.items()
                                   if h==side and f==2 and i>=k and name=='grasp')),None)
    for name,fields in [('xyz',[0]),('rot6d',[1]),('pose',[0,1]),('opening',[2])]:
        if fields==[2] and close is None:continue
        keys = [(side,f,close if f==2 else k) for f in fields]
        if all(key in anchors for key in keys):
            yield name,keys,{key:v for key,v in anchors.items() if key not in keys}


def run_case(t,s,sha,arms):
    os.environ['SIM_TWIN_TASK'] = sim.tasks[t]
    bank = sim.bank(t)
    assert bank['sha256']==sha and s in bank['seeds']
    row = bank['by_seed'][str(s)]
    mode,path = find(t,s)
    rec = dict(t=t,seed=s,task=sim.tasks[t],scenes=sha,source=mode,trials={})
    if not path:return rec
    act,q,w = source(t,s,row,sha,mode,path)
    rec.update(source_hash=digest(act),length=len(act))
    def trial(name,cmd,extra=None):
        assert np.isfinite(cmd).all() and cmd.shape==act.shape
        st = time.monotonic()
        r,_,_ = sim.replay(t,s,row,cmd,0,w)
        assert r['error']<=1e-5
        r.update(command_sha256=digest(cmd),physics_s=round(time.monotonic()-st,3))
        if extra:r.update(extra)
        rec['trials'][name] = r
        return r['ok'] and r['stable']
    if not trial('original',act):
        rec['status']='unstable_source'
        return rec
    raw = np.vstack((q[0],act)).astype(float)
    route = np.stack([arm183.poses(arms,a,pad=0.) for a in raw])
    route[...,7] = route[...,7].clip(0,1)
    base = marks(raw,t)
    rec['semantic_count'] = len(base)
    def project(name,points,deleted=()):
        y = route if points is None else interp(route,points)
        cmd,err = arm183.project(arms,raw[0],y[1:],pad=0.)
        details = dict(max_ik_mm=float(1000*err[...,0].max()),max_ik_rad=float(err[...,1].max()))
        if points is not None:
            details.update(fields=len(points),arm_times=len({(a,k) for a,f,k in points if f!=2}),
                           opening=sum(f==2 for _,f,_ in points),support=sum(v=='support' for v in points.values()))
        if deleted:details['deleted']=deleted
        return trial(name,cmd,details)
    project('dense_ik',None)
    chosen = base
    for stage,tol in [('semantic',None),('support3mm',(.003,.035,.06)),('support1mm',(.001,.012,.02))]:
        if tol:chosen = supplement(route,base,tol)
        if project(stage,chosen):
            rec.update(status='qualified',chosen=stage,points=describe(route,chosen))
            break
    else:
        rec.update(status='interpolation_failed',points=describe(route,base))
        return rec
    for name,removed,reduced in deletions(chosen):
        project('drop_'+name,reduced,removed)
    return rec


def worker(args,scenes):
    global np,sim,arm183,Rotation,Slerp
    import numpy as np
    import rebuild as sim
    import arm183
    from scipy.spatial.transform import Rotation,Slerp
    from sim_cpu79 import prepare_physics
    os.nice(10)
    prepare_physics()
    sim.init()
    arms = arm183.load(H/'x185/kinematics.npz')
    for t,s,sha in scenes[args.worker::args.jobs]:
        if (OUT/'hold').exists():return
        dest = OUT/f'{t}-{s}.json'
        if dest.exists() and read(dest).get('status') not in ('error',None):continue
        try:
            with open(os.devnull,'w') as log,contextlib.redirect_stdout(log):
                rec = run_case(t,s,sha,arms)
        except Exception as e:
            traceback.print_exc()
            rec = dict(t=t,seed=s,status='error',message=repr(e),trials={})
        save(dest,rec)
        print('semantic186',t,s,rec.get('status','missing'),
              {k:int(v['stable'] and v['ok']) for k,v in rec['trials'].items()},flush=True)


def summarize(scenes):
    from statistics import median
    rows = [read(OUT/f'{t}-{s}.json') for t,s,_ in scenes if (OUT/f'{t}-{s}.json').exists()]
    report = {}
    for t in sorted({t for t,s,_ in scenes}):
        sub = [r for r in rows if r['t']==t]
        q = dict(requested=sum(i==t for i,s,_ in scenes),recorded=len(sub),
                 status=dict(Counter(r.get('status','missing') for r in sub)))
        for key in sorted(set(k for r in sub for k in r['trials'])):
            trials = [r['trials'][key] for r in sub if key in r['trials']]
            q[key] = [sum(x['ok'] and x['stable'] for x in trials),len(trials)]
        good = [r for r in sub if r.get('status')=='qualified']
        if good:
            chosen = [r['trials'][r['chosen']] for r in good]
            # Independent removals do not compose. Select only a single tested rollout.
            best = [min((v for v in r['trials'].values()
                         if 'fields' in v and v['ok'] and v['stable']),
                        key=lambda x:(x['fields'],x['arm_times']+x['opening'])) for r in good]
            q['qualified_stage'] = dict(Counter(r['chosen'] for r in good))
            q['median'] = dict(fields=median(v['fields'] for v in chosen),
                               support_fields=median(v['support'] for v in chosen),
                               best_fields=median(v['fields'] for v in best),
                               best_arm_times=median(v['arm_times'] for v in best),
                               best_grip_times=median(v['opening'] for v in best),
                               best_guides=median(v['arm_times']+v['opening'] for v in best))
            q['drop_same_commands'] = dict(Counter(
                k for r in good for k,v in r['trials'].items() if k.startswith('drop_')
                and v['command_sha256']==r['trials'][r['chosen']]['command_sha256']))
        report[t] = q
    print(json.dumps(report),flush=True)
    return int(len(rows)!=len(scenes) or any(r.get('status')=='error' for r in rows))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--jobs',type=int,default=5)
    cli.add_argument('--worker',type=int,help=argparse.SUPPRESS)
    cli.add_argument('--limit',type=int,default=48)
    cli.add_argument('--task',type=int,choices=range(5))
    cli.add_argument('--inventory',action='store_true')
    cli.add_argument('--summary',action='store_true')
    a = cli.parse_args()
    assert 1<=a.limit<=48 and a.jobs>=1
    tasks = panel()
    scenes = [(t,r['cases'][i][0],r['bank_sha256']) for i in range(a.limit)
              for t,r in enumerate(tasks) if a.task is None or a.task==t]
    if a.inventory:
        for t in sorted(set(t for t,s,_ in scenes)):
            print(t,dict(Counter(find(t,s)[0] for task,s,_ in scenes if task==t)),flush=True)
        return 0
    if a.summary:return summarize(scenes)
    if a.worker is not None:
        try:
            worker(a,scenes)
            os._exit(0)
        except BaseException:
            traceback.print_exc()
            os._exit(1)
    from cpu import AP,B,cfg
    OUT.mkdir(parents=True,exist_ok=True)
    env = dict(cfg,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
    count = min(a.jobs,len(scenes))
    workers = [subprocess.Popen([AP,'-Bu',str(Path(__file__).resolve()),*sys.argv[1:],
               '--jobs',str(count),'--worker',str(i)],cwd=B/'rpent',env=env) for i in range(count)]
    codes = [p.wait() for p in workers]
    return max(summarize(scenes),int(any(codes)))


if __name__=='__main__':
    sys.exit(main())
