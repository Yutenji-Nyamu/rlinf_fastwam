"""One proposal, one CPU preview. Only sparse goals travel back to the model."""
from pathlib import Path
import os,sys,subprocess,time,json,atexit
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
DOC=ROOT/'rlinf/docs/rpent_robotwin_pi05/visual_steering_20261202/gar'


def _pack(decision,goals,budget):
    if budget not in range(5):raise ValueError('budget')
    selected=goals[:budget]
    values=np.zeros((50,14),dtype=np.float32)
    mask=np.zeros_like(values,dtype=bool)
    for e in selected:
        j=e['offset']
        here=e['slot']-1,slice(j,j+len(e['values']))
        if mask[here].any():raise ValueError('duplicate target')
        values[here]=e['values']
        mask[here]=True
    d=dict(decision,phase='reactive_'+decision['route'],available=len(goals),goals=selected,
           planned=len(selected),budget=budget)
    return d,values,mask


def _goals(ticket,cmds,stages):
    from pool140_index import select
    from route142_labels import targets
    n=len(cmds)
    if not n:return []
    name=ticket['route']
    if (name=='release' and n==1 or
          name in ('prevent','regrasp') and n in (264,277) or
          name in ('place','reopen') and n in (33,46)) and cmds[-1,6]>.9:
        events=targets(name,cmds,'no_lower')
    elif name in ('prevent','regrasp'):
        events=[('clear_open',12,6),('clear',24,0),('approach_pick',40,0)]
    elif stages and stages[0][1]=='pull':
        events=[('approach_handle',min(50,n),7)]
    else:
        opening=np.flatnonzero(cmds[:,6]>.90)
        stop=min(50,n,int(opening[0]) if len(opening) else n)
        events=[(role,t,0) for role,t in (('clear_lip',10),('center',25),('lower',35)) if t<=stop]
        if len(opening):events.append(('full_open',int(opening[0])+1,6))
    return [dict(role=r,slot=int(t),offset=int(j),values=cmds[t-1,j:j+(1 if j in (6,13) else 6)].tolist())
            for r,t,j in select(events,0,n,100)]


class Preview:
    """This object exists only in a separate non-rendering OS process."""
    def __init__(self,sim,seed):
        self.sim,self.seed=sim,int(seed)
        self.cal=json.loads((HERE/'calibration119.json').read_bytes())
        self.used=None
        self.ep=None

    def restore(self,cmds):
        from planner119 import Arm
        ep=self.sim['restore'](self.seed)
        arm=Arm(ep.task.robot,'left')
        for c in cmds:ep.task.take_action(c.copy(),action_type='qpos')
        return ep,arm

    def sample(self):
        from cabinet_slots import handle_position
        ep=self.ep
        st=ep.env._robot_state(ep.sub)
        bits=self.contact()
        return np.r_[self.sim['points'](ep.task).ravel(),st['left_tcp_pose'][:3],st['right_tcp_pose'][:3],
                     st['left_gripper'],st['right_gripper'],handle_position(ep.task),bits[0,0],bits[1,1]]

    def start(self,past,xyz):
        if self.used is None or not np.array_equal(self.used,past):
            self.ep,_=self.restore([])
            self.contact=self.sim['touched'](self.ep.task,[self.ep.task.object,self.ep.task.cabinet])
            self.history=[self.sample()]
            for c in past:
                self.ep.task.take_action(c.copy(),action_type='qpos')
                self.history.append(self.sample())
        self.used=None
        d=float(abs(self.history[-1][:6]-xyz).max())
        if d>1e-5:raise ValueError(f'CPU prefix error {d}')
        return d

    def plan(self,past,xyz,proposal):
        from route141_all_policy import route
        from route141_replay import recover
        t=len(past)
        err=self.start(past,xyz)
        if t==0:
            from vision110 import finger_joints
            empty=finger_joints(self.ep.task.robot)
        held={}
        quick_release=False
        def preview(q):
            task=self.ep.task
            for c in q:
                task.take_action(c.copy(),action_type='qpos')
                self.history.append(self.sample())
                if task.eval_success:break
            states=np.array(self.history[t+1:])
            self.used=np.concatenate((past,q[:len(states)]))
            def settle():
                self.used=None
                for _ in range(200):
                    task.robot.set_gripper(1.,'left')
                    task.scene.step()
                x,y=self.sim['points'](task)
                return round(1000*float(abs(x[:2]-y[:2]).max()),3)
            return states,settle

        def simulate(ticket,axis,tilt):
            nonlocal held,quick_release
            cut=ticket['cut']
            if not t<=cut<=t+len(proposal):return dict(stop='cut outside proposal')
            if ticket['route']=='release' and cut-t<len(proposal):
                # Same entry guard as recover() -> local('release'). The controller only changes
                # the jaw and returns no routing signals after that one action.
                from route141 import local
                w=self.history[cut]
                observed=dict(xyz=w[:6].reshape(2,3),contacts=np.array([[w[17]]]),grip=w[12:14])
                if local('release',observed,self.history[0][:6].reshape(2,3))!='release':
                    return dict(stop='not_ready')
                q=proposal[cut-t].copy()
                q[6]=1.
                held=dict(xyz=w[:6].tolist(),commands=q[None],stages=[])
                quick_release=True
                return {}
            ep,arm=self.restore(np.concatenate((past,proposal[:cut-t])))
            start=self.sim['points'](ep.task).ravel()
            original=ep.task.take_action
            commands=[]
            def capture(q,*a,**kw):
                commands.append(q.copy())
                return original(q,*a,**kw)
            ep.task.take_action=capture
            try:
                out=recover(ep,self.sim,arm,self.history[0][:6].reshape(2,3),
                            ticket,self.cal,proposal,axis,tilt)
            except ValueError as exc:
                return dict(stop=str(exc)[:70])
            finally:
                ep.task.take_action=original
            held=dict(xyz=start.tolist(),commands=np.array(commands),stages=out['stages'])
            return {k:out[k] for k in ('stop','opened','jam','distance','contact') if k in out}

        row=route(np.asarray(self.history),proposal,preview,simulate)
        row.setdefault('reason','clear')
        row.update(first=t,preview_error=err,quick_release=quick_release)
        if t==0 and row['route']=='continue' and len(self.history)==51:
            from guard143 import reaxis
            alternative=reaxis(self,empty,proposal[-1],row)
            if alternative:return alternative
        if row['route'] in ('continue','review'):
            row['cut']=t+len(proposal)
            return dict(decision=row,goals=[])
        goals=_goals(row,held['commands'],held['stages'])
        if not goals:
            return dict(decision=dict(row,route='review',cut=t+len(proposal)),goals=[])
        return dict(decision=row,goals=goals,xyz=held['xyz'])


_WORKER=None


def shutdown():
    global _WORKER
    worker,_WORKER=_WORKER,None
    if worker is None:return
    try:worker.stdin.close()
    except BrokenPipeError:pass
    try:worker.wait(timeout=2.)
    except subprocess.TimeoutExpired:
        worker.terminate()
        try:worker.wait(timeout=2.)
        except subprocess.TimeoutExpired:worker.kill();worker.wait()
    worker.stdout.close()


atexit.register(shutdown)


class Reactive:
    """Parent owns actual observations. The auxiliary process owns only CPU rollouts."""
    def __init__(self,task,env,sub,seed):
        self.task,self.seed=task,int(seed)
        self.commands=[]
        self.pending=None
        self.proc=None

    def observe(self,cmd14):
        a=np.asarray(cmd14,dtype=float)
        if a.shape!=(14,):raise ValueError('command')
        self.commands.append(a.copy())

    def _xyz(self):
        from size_eval_episode import points
        return points(self.task).ravel()

    def _query(self,proposal):
        import select
        global _WORKER
        fresh=self.proc is None
        if _WORKER is not None and _WORKER.poll() is not None:shutdown()
        if _WORKER is None:
            from cabinet_collect113 import cpu_env
            cfg=cpu_env()
            cfg['PYTHONPATH']=os.pathsep.join([str(HERE),str(DOC),cfg['PYTHONPATH']])
            _WORKER=subprocess.Popen([sys.executable,'-Bu',str(HERE/'reactive142.py')],
                  cwd=ROOT/'rpent',env=cfg,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        self.proc=_WORKER
        msg=dict(reset=fresh,seed=self.seed,past=np.asarray(self.commands).tolist(),xyz=self._xyz().tolist(),proposal=proposal.tolist())
        self.proc.stdin.write(json.dumps(msg,allow_nan=False)+'\n')
        self.proc.stdin.flush()
        if not select.select([self.proc.stdout],[],[],120)[0]:raise TimeoutError('CPU proposal')
        line=self.proc.stdout.readline()
        if not line:raise RuntimeError(f'CPU preview exited {self.proc.poll()}')
        return json.loads(line)

    def plan(self,proposal,budget=4):
        t=len(self.commands)
        q=np.asarray(proposal,dtype=float)[:min(50,700-t)]
        if q.ndim!=2 or not 0<len(q)<=50 or q.shape[1]!=14 or not np.isfinite(q).all():
            raise ValueError('proposal')
        if self.pending is not None:raise RuntimeError('takeover pending')
        if budget==0:return _pack(dict(route='continue',reason='free',first=t,cut=t+len(q)),[],0)
        before=time.monotonic()
        try:
            reply=self._query(q)
        except (TimeoutError,RuntimeError,OSError,ValueError) as exc:
            import traceback
            traceback.print_exc()
            shutdown()
            self.proc=None
            reply=dict(error=type(exc).__name__,detail=str(exc)[:160])
        if 'error' in reply:
            self.proc=None
            return _pack(dict(route='review',reason='preview_error',error=reply['error'],detail=reply['detail'],
                              first=t,cut=t+len(q),cpu_s=round(time.monotonic()-before,4)),[],budget)
        d=reply['decision']
        d['cpu_s']=round(time.monotonic()-before,4)
        if reply['goals'] and d['cut']>t:
            self.pending=reply
            return _pack(dict(d,pending=True),[],budget)
        return _pack(d,reply['goals'],budget)

    def takeover(self,budget=4):
        waiting=self.pending
        if not waiting or len(self.commands)!=waiting['decision']['cut']:raise RuntimeError('wrong handoff time')
        self.pending=None
        d=waiting['decision']
        if np.max(abs(self._xyz()-waiting['xyz']))>1e-5:
            return _pack(dict(d,route='review',reason='handoff drift'),[],budget)
        return _pack(d,waiting['goals'],budget)

    def close(self):
        # One resident worker per evaluation OS process. A fresh episode resets all simulator state.
        self.pending=None
        self.commands.clear()
        self.proc=None


if __name__=='__main__':
    import traceback
    # Isolate SAPIEN's process-wide CPU-only patches and native stdout messages.
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    pipe=os.fdopen(os.dup(1),'w',buffering=1)
    with open(os.devnull,'w') as null:os.dup2(null.fileno(),1)
    try:
        from cabinet_preview75 import api
        import gc
        sim=api()
        engine=None
        for line in sys.stdin:
            item=json.loads(line)
            try:
                if item['reset'] or engine is None or engine.seed!=item['seed']:
                    engine=None
                    gc.collect()
                    engine=Preview(sim,item['seed'])
                answer=engine.plan(np.asarray(item['past'],float).reshape(-1,14),
                                   np.asarray(item['xyz'],float),np.asarray(item['proposal'],float))
            except Exception as exc:
                traceback.print_exc()
                engine=None
                answer=dict(error=type(exc).__name__,detail=str(exc)[:160])
            print(json.dumps(answer,allow_nan=False,default=lambda v:v.item()),file=pipe)
        os._exit(0)
    except BaseException:
        traceback.print_exc()
        os._exit(1)
