"""Offline paired tests on 48k failures. Replay exact prefixes, never change benchmark results."""
from pathlib import Path
import os,sys,contextlib,gc,io,json
import numpy as np

def batch():
    # Freeze the state immediately before the first observed intervention.
    for seed,t in [(1681,100),(1692,200),(1242,400),(1519,200),(1891,200)]:
        yield seed,t,'teacher'
        for what in ('teach_arm','teach_jaw','meet_goals'):
            yield seed,t,what
        if seed in (1519,1692,1891):
            for v in ('auto_arm','auto_jaw'):
                yield seed,t,v
    for seed,t in [(871,200),(871,150),(871,141),(871,125),(871,100),(871,50),
                   (1242,100),(1242,200),(1681,37),(1681,50)]:
        yield seed,t,'early'

def run(sim,base,seed,t,what):
    from planner119 import Arm
    from route141_replay import recover
    from route141 import choose
    from reactive142 import _goals
    limits = (base/'candidates-all.json')
    dirs={v['mode']:base/'rollouts'/v['label']/'formal/A'/f'seed-{seed}'
          for v in json.loads(limits.read_bytes()) if v['step']==48000}
    path=dirs['reactive']
    with np.load(path/'executed142.npz')as a:
        rx=a['issued14']
        truth=np.c_[a['object_xyz'],a['drawer_xyz']]
    with np.load(dirs['guided-k0']/'executed142.npz')as a:auto=a['issued14']
    assert np.array_equal(rx[:t],auto[:t])
    records=[json.loads(l)for l in (path/'reaction.jsonl').read_bytes().splitlines()]
    d=next((r['decision']for r in records if r['start']==t and r['outcome']in ('reobserved','regenerated')),None)
    cal=json.loads((base.parent/'eval143/calibration119.json').read_bytes())
    if what=='early':
        d=dict(route='prevent'if t<50 else 'regrasp',cut=t,first=t,reason='counterfactual')
    assert d and d['cut']==t
    prefix_error=0
    def restore():
        nonlocal prefix_error
        ep=sim['restore'](seed)
        origin=sim['points'](ep.task).copy()
        arm=Arm(ep.task.robot,'left')
        for i,q in enumerate(rx[:t]):
            ep.task.take_action(q.copy(),action_type='qpos')
            er=float(abs(sim['points'](ep.task).ravel()-truth[i]).max())
            prefix_error=max(prefix_error,er)
        assert prefix_error<1.e-5 and not ep.task.eval_success
        return ep,arm,origin
    proposed=rx[t:t+50]
    rec=dict(seed=seed,t=t,test=what)
    def execute(ticket,axis,tilt):
        ep,arm,origin=restore()
        cmds=[]
        old=ep.task.take_action
        def capture(a,*args,**kw):
            cmds.append(a.copy())
            return old(a,*args,**kw)
        ep.task.take_action=capture
        try:
            out=recover(ep,sim,arm,origin,ticket,cal,proposed.copy(),axis,tilt)
        except ValueError as e:
            out=dict(stop=str(e)[:64])
        finally:
            ep.task.take_action=old
        return out,np.array(cmds)
    if what=='early':
        trials=[]
        def probe(tic,a,l):
            o,cmd=execute(tic,a,l)
            trials.append(dict(axis=a,tilt=l,n=len(cmd),**{k:v for k,v in o.items()if k in ('stop','success','steps','contact','bits','rise_mm','delta_mm')}))
            return o
        result=choose(d,probe)
        return dict(rec,trials=trials,route=result['route'],err=prefix_error)
    out,teacher=execute(d,d.get('axis','x'),d.get('tilt',False))
    assert len(teacher) and 'stop' not in out,(seed,t,out)
    expected=_goals(d,teacher,out['stages'])
    mismatches=[]
    for g in d['goals']:
        s=g['slot']-1;j=g['offset'];v=g['values']
        mismatches.append(float(abs(teacher[s,j:j+len(v)]-v).max()))
    rec.update(teacher=bool(out.get('success')),end=out.get('steps'),err=prefix_error,
               goal_error=max(mismatches),labels_match=sorted((g['role'],g['slot']) for g in d['goals'])==sorted((g['role'],g['slot']) for g in expected[:4]))
    if what=='teacher':
        rec.update(delta=out.get('delta_mm'),stages=out.get('stages'))
        return rec
    # Each swap holds all other commands on the recorded reactive path.
    q=rx[t:t+min(100,700-t)].copy()
    if what.startswith(('auto','teach')):
        bank=auto[t:] if what.startswith('auto')else teacher
        j=slice(0,6) if what.endswith('arm')else slice(6,7)
        n=min(len(q),len(bank),50)
        q[:n,j]=bank[:n,j]
    else:
        for g in d['goals']:
            i=g['slot']-1;j=g['offset'];v=g['values']
            q[i,j:j+len(v)]=v
    ep,_,origin=restore()
    touch=sim['touched'](ep.task,[ep.task.object,ep.task.cabinet])
    got=None;measures=[]
    for n,c in enumerate(q,1):
        ep.task.take_action(c.copy(),action_type='qpos')
        ob,dr=sim['points'](ep.task)
        tcp=ep.env._robot_state(ep.sub)['left_tcp_pose']
        if n in (12,20,25,33,45,50,80,100)or ep.task.eval_success:
            measures.append([t+n,round(1000*float(np.linalg.norm((ob-dr)[:2])),1),
                      round(1000*float(np.linalg.norm(ob[:2]-np.array(tcp[:2]))),1),
                      round(1000*float(ob[2]-origin[0,2]),1),int(touch()[0,0])])
        if ep.task.eval_success:
            got=t+n
            break
    return dict(rec,hit=got,measure=measures)

if __name__=='__main__':
    from cabinet_preview75 import api
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    sim=api()
    root=Path(sys.argv[1])
    for job in list(batch())[int(sys.argv[2])::int(sys.argv[3])]:
        with contextlib.redirect_stdout(io.StringIO()):result=run(sim,root,*job)
        print('TEST147 '+json.dumps(result,default=lambda v:v.item()),flush=True)
        gc.collect()
    os._exit(0)
