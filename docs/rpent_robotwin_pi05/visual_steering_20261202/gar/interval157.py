"""Replay physical intermediate branches in the existing CPU simulator. Never modifies a training pool."""
import os,sys,contextlib,io,time,gc,statistics
from switch155 import M,G,read,write
D=M/'follow-bank154'
OUT=M/'interval157'
PAIRS=read(D/'manifest.json')['pairs']
ALPHAS=(.5,.25,.75)
def trial(sim,r,alpha):
    import numpy as np
    with np.load(D/(r['name']+'.npz')) as z:
        a,b=z['commands_a'],z['commands_b']
        obs,y=z['state'],z['actions']
    t=r['start']; f=r['events'][0]; g=t+f; off=r['offset']; cols=slice(off,off+6)
    assert a.shape==b.shape and np.array_equal(a[:t],b[:t])
    cmd=a+alpha*(b-a)
    assert np.array_equal(cmd[:t],a[:t])
    ep=sim['restore'](r['seed']);task=ep.task
    def state():return np.asarray(ep.env._robot_state(ep.sub)['qpos_target14'],dtype=np.float32).copy()
    pre=state() if t==0 else None
    goal=None; buf=[state()]
    for i,row in enumerate(cmd,1):
        task.take_action(row.copy(),action_type='qpos')
        buf.append(state())
        if i==t:pre=buf[-1]
        if i==g:goal=buf[-1][cols]
        if task.eval_success:break
    same=bool(np.array_equal(pre,obs))
    assert same and goal is not None,(r['name'],i,g)
    ok=bool(task.eval_success)
    for _ in range(200):task.scene.step()
    stable=bool(task.check_success())
    arms=y[:,f-1,cols].astype(float)
    expected=arms[0]+alpha*(arms[1]-arms[0])
    def degrees(x):return round(float(np.abs(np.rad2deg(x)).max()),6)
    magnitude=degrees(arms[1]-arms[0])
    err=degrees(expected-goal)
    nearest=min(degrees(goal-arms[0]),degrees(goal-arms[1]))
    if ok and stable:
        np.save(OUT/(r['name']+'-'+str(alpha)+'.npy'),np.array(buf))
    return dict(key=r['name'],alpha=alpha,stage=r['stage'],n=i,success=ok,settled=stable,
                same_state=same,goal_gap_deg=magnitude,error_deg=err,nearest_deg=nearest)
def collect():
    rows=[read(OUT/f"{r['name']}-{a}.json")for r in PAIRS for a in ALPHAS]
    stages={}
    for key in ('grasp','handle','carry','place','retreat'):
        part=[x for x in rows if x['stage']==key]
        found={x['key']for x in part}
        ok=[x for x in part if x['success']and x['settled']]
        stages[key]=dict(test=len(part),task=sum(x['success']for x in part),stable=len(ok),
          all_three=sum(sum(x['key']==k for x in ok)==3 for k in found),
          at_least_one=len({x['key']for x in ok}),mid=sum(x['alpha']==.5 for x in ok),
          median_gap=statistics.median(x['goal_gap_deg']for x in part),distinct=sum(x['nearest_deg']>=1 for x in ok))
    print(stages,flush=True)
    write(M/'interval157.json',dict(stages=stages,trials=rows))
if __name__=='__main__':
    if sys.argv[1]in ('start','check'):
        OUT.mkdir(exist_ok=True)
        if sys.argv[1]=='start':
            for _ in range(600):
                if (G/'handoff157/resume.json').exists():break
                time.sleep(2)
            else:raise TimeoutError('Waiting for exclusive GPU timing to end')
        from profile156 import worker
        worker('interval157.py',collect,10)
    else:
        from cabinet_preview75 import api
        sim=api()
        chunk=PAIRS[int(sys.argv[2])::int(sys.argv[3])]
        for alpha in ALPHAS:
            for r in chunk:
                f=OUT/f"{r['name']}-{alpha}.json"
                if f.exists():continue
                with contextlib.redirect_stdout(io.StringIO()):row=trial(sim,r,alpha)
                write(f,row)
                print(row['key'],alpha,row['success'],row['settled'],flush=True)
                gc.collect()
        os._exit(0)
