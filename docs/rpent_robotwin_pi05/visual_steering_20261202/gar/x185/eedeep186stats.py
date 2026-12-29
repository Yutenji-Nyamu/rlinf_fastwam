"""Read the five matching task panels. Use the project's CPU Python with NumPy.
python eedeep186stats.py /path/to/handoff182 [--formal-only]
"""
from pathlib import Path
import sys, json, collections
import numpy as np

def read(p):
    return json.loads(p.read_text())

def prefix(x,y):
    a=min(len(x),len(y))
    return int(np.cumprod(np.all((x[:a]==y[:a]).reshape(a,-1),axis=1)).sum())

def summary(rows, native_pi=False):
    steps=sum(r['steps'] for r in rows)
    d=dict(n=len(rows),steps=steps,calls=sum(len(r['calls']) for r in rows),success=sum(r['success'] for r in rows))
    if native_pi:
        d.update(reset_s=sum(r['reset'] for r in rows),policy_s=sum(r['policy_wall'] for r in rows),
                 execution_incl_pixels_policy_s=sum(r['execution'] for r in rows),
                 exec_incl_pixels_ms=1000*sum(r['execution']-r['policy_wall'] for r in rows)/steps)
    else:
        for key in ['reset_s','execution_s','policy_s','pixels_s','wall','preview_s']:
            d[key]=sum(r[key] for r in rows)
        d.update(exec_ms=d['execution_s']*1000/steps,exec_incl_pixels_ms=(d['execution_s']+d['pixels_s'])*1000/steps)
    return {k:(round(v,5) if isinstance(v,float) else v) for k,v in d.items()}

def plus(now):
    # Only count formal results. A rehearsal or forced rerun is not an evaluation.
    rows=collections.defaultdict(collections.Counter)
    for fn in now.rglob('result.json'):
        r=read(fn)
        if r.get('space')!='ee' or 'planner' not in r:continue
        k=r['task']+('/reactive' if r['reactive'] else '/autonomous')
        rows[k].update(r['planner'])
        rows[k]['episodes']+=1
        rows[k]['executed']+=r['steps']
        rows[k]['branch_replay']+=r.get('carried',{}).get('replayed',0)
    totals=collections.Counter()
    for info in rows.values():
        totals.update(info)
    if not totals:
        return {}
    rows['all']=totals
    for info in rows.values():
        solved=info['solved']
        replayed=info['replayed']
        n=solved+replayed
        info['hit_fraction']=round(replayed/n,7) if n else None
        info['solve_ms']=round(1000*info['solved_seconds']/solved,5) if solved else None
        info['replay_ms']=round(1000*info['replayed_seconds']/replayed,5) if replayed else None
    return rows

def main(w):
    m=w.parent/'review146'
    n=w/'native186/scores'
    allx=[];allg=[];allp=[];totals=collections.Counter()
    panel=[]
    goals=set(); starts=set()
    for t in range(5):
        allfiles=sorted((n/str(t)/'5').glob('*/result.json'))
        assert len(allfiles)==48
        task=read(allfiles[0])['task']
        native=(m/'multi181/tasks'/task if t==0 else w/'mid182/native'/task)/'episodes'
        pi={r['seed']:r for r in (read(f) for f in native.glob('*/result.json'))}
        c=collections.Counter()
        xs=[];gs=[];ps=[]
        for fn in allfiles:
            x=read(fn)
            seed=x['seed']
            auto=w/'mid182/autonomous/100000'/str(t)/'5'/str(seed)
            react=w/'mid182/scores/100000'/str(t)/'5'/str(seed)
            g=read(auto/'result.json');r=read(react/'result.json');p=pi[seed]
            assert all(row['task']==task and row['seed']==seed for row in (x,g,p,r))
            c['native_X_first160']+=min(160,x['steps'])
            c['same_instruction_pi']+=int(x['text']==p['language'])
            c['same_instruction_gar']+=int(x['text']==g['text'])
            xs.append(x);gs.append(g);ps.append(p)
            with np.load(fn.with_name('tape.npz')) as data:
                cmd=data['commands']; state=data['states']
            assert cmd.shape==(x['steps'],16) and state.shape==(x['steps']+1,40)
            for side in [0,1]:
                targets=np.ascontiguousarray(cmd[:,8*side:8*side+7].astype(np.float64))
                joints=state[:-1,14+6*side:20+6*side]
                c['arms']+=len(targets)
                c['goal_within']+=len(targets)-len(set(map(bytes,targets)))
                c['goal32_within']+=len(targets)-len(set(map(bytes,targets.astype('f4'))))
                c['goal32_and_arm5_within']+=len(targets)-len(set(map(bytes,np.c_[targets.astype('f4'),np.round(joints,5)])))
                for a,b in zip(targets,joints):
                    k=side,bytes(a)
                    j=k,bytes(b)
                    c['goal_even_cross_scene']+=int(k in goals)
                    c['goal_and_arm_even_cross_scene']+=int(j in starts)
                    goals.add(k);starts.add(j)
            # Proxy for the potential to share an observation and action prefix between conditions.
            with np.load(auto/'tape.npz')as a, np.load(react/'tape.npz')as b:
                ac=a['commands'];bc=b['commands'];sa=a['states'];sb=b['states']
                q=prefix(ac,bc)
                qj=min(q,prefix(sa[:-1],sb[:-1]))
                c['pi_same_command_prefix']+=q
                c['pi_same_command_and_state_prefix']+=qj
                c['pi_identical_trajectory']+=int(qj==len(ac)==len(bc))
                c['pi_identical_first160']+=int(qj>=160)
                c['pi_pair_steps']+=len(ac)+len(bc)
                c['pi_reactive_steps']+=len(bc)
                c['pi_branch_replay']+=r.get('carried',{}).get('replayed',0)
                c['pi_common_prefix_before160']+=min(160,qj)
                c['pi_prefix_all_available160']+=int(qj>=min(160,len(ac),len(bc)))
                c['pi_first_raw160_same']+=int(np.array_equal(a['raw'][0],b['raw'][0]))
        allx.extend(xs);allp.extend(ps);allg.extend(gs)
        totals.update(c)
        panel.append(dict(task=task,nativeX=summary(xs),piGAR=summary(gs),nativePi=summary(ps,True),reuse=c))
    return dict(tasks=panel,total=dict(nativeX=summary(allx),piGAR=summary(allg),nativePi=summary(allp,True),
            reuse=totals),formal=plus(w/'poolplus186/full/x186'))
if __name__=='__main__':
    root=Path(sys.argv[1])
    print(json.dumps(plus(root/'poolplus186/full/x186') if '--formal-only' in sys.argv else main(root)))
