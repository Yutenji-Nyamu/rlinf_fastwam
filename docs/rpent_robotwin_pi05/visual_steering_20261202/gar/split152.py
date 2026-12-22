"""Reuse the exact proposal preview. After withdrawing, recompute approach using the observed scene."""
import numpy as np

def repeat(self,past,xyz,proposal):
    t=len(past)
    used=self.used
    if used is None or len(used)<=t or len(self.history)!=len(used)+1:return
    n=len(used)-t
    if n>len(proposal) or (n<len(proposal) and not self.ep.task.eval_success):return
    if not np.array_equal(used[:t],past) or not np.array_equal(used[t:],proposal[:n]):return
    if np.max(np.abs(self.history[t][:6]-xyz))>1e-5:return
    from verify148 import metrics
    return metrics(self.history[t],np.asarray(self.history[t+1:]),proposal)

def fresh(self,past,xyz,axis):
    from planner119 import Arm
    from route140_retry import relocate
    from scipy.spatial.transform import Rotation
    self.start(past,xyz)
    ep=self.ep;task=ep.task
    st=ep.env._robot_state(ep.sub)
    obj=self.sim['points'](task)[0]
    tip=st['left_tcp_pose'].copy()
    rot=Rotation.from_quat(np.roll(task.object.get_pose().q,-1)).as_matrix()
    u=rot[:,int(np.argmin(abs(rot[2])))]
    a=np.arctan2(u[1],u[0])+(np.pi/2 if axis=='y' else 0.)
    choices=[Rotation.from_rotvec([0.,0.,a+d])*Rotation.from_rotvec([0.,np.pi/2,0.]) for d in (0.,np.pi)]
    cur=Rotation.from_quat(np.roll(tip[3:],-1))
    tip[3:]=np.roll(min(choices,key=lambda r:(r*cur.inv()).magnitude()).as_quat(),1)
    event=relocate(Arm(task.robot,'left'),st['qpos_target14'].copy(),tip,obj,.759-obj[2])
    goals=[]
    if event is not None:
        high,low,_,closed=[e[2] for e in event]
        goals=[dict(role=r,slot=t,offset=j,values=np.atleast_1d(x).tolist())for r,t,j,x in
               [('pick',32,0,low),('close_end',48,6,closed),('approach_pick',16,0,high)]]
    return dict(route='reacquire' if goals else 'review',reason='fresh_after_clear' if goals else 'no_ik',
        cut=len(past),first=len(past),goals=goals,axis=axis)
def edit(src,old,new):
    assert src.count(old)==1,old
    return src.replace(old,new)
def controller(s):
    s=edit(s,'    self.start(past,xyz)','''    from split152 import repeat
    prior=repeat(self,past,xyz,proposal)
    if prior is not None:return prior
    self.start(past,xyz)''')
    s=edit(s,'return dict(frames=n,','return dict(contact_end=int(states[-1,17]),frames=n,')
    s=edit(s,"    elif route in ('place','release','reopen'):", """    elif route=='reacquire':
        if alt['contact_end']!=3:return 'no_grip'
    elif route in ('place','release','reopen'):""")
    s=edit(s,'        self.recheck=None\n    def plan','''        self.recheck=None
        self.after_clear=None
    def stop(self,step):
        return bool(self.after_clear and self.after_clear[0]==step) or super().stop(step)
    def plan''')
    s=edit(s,"        return plan_of('proposal')","""        if self.after_clear:
            target,axis=self.after_clear
            assert self.begin==target
            self.after_clear=None
            info=self.engine._query(np.zeros((1,14)),inspect_only='relocate_'+axis)
            if 'error'in info:raise RuntimeError(str(info))
            self.ready=info
        return dict(plan_of('proposal'),channel=self.channel)""")
    s=edit(s,'requested=plan_of(route,goals)','requested=dict(plan_of(route,goals),channel=self.channel)')
    s=edit(s,"                base=inspect(actions)","""                split=route in ('prevent','regrasp')and 700-t>=74
                if split:
                    clear=[e for e in decision['goals'] if e['slot']<=24]
                    if clear:decision=dict(decision,goals=clear)
                    else:split=False
                base=inspect(actions)""")
    s=edit(s,'                        alt=inspect(cand[-1])','                        alt=inspect(cand[-1][:24] if split else cand[-1])')
    s=edit(s,"                            if route in ('regrasp','prevent'):self.recheck=t+92","""                            if split:self.after_clear=(t+24,decision.get('axis')or'x')
                            elif route=='reacquire':self.recheck=t+68
                            elif route in ('regrasp','prevent'):self.recheck=t+92""")
    s=edit(s,"stop=self.until,","stop=self.after_clear[0] if self.after_clear else self.until,")
    return s
def engine(s):
    return edit(s,"                if mode=='observed':","""                if isinstance(mode,str) and mode.startswith('relocate_'):
                    from split152 import fresh
                    answer=fresh(engine,past,xyz,mode.split('_')[-1])
                elif mode=='observed':""")
