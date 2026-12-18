"""Single drawer task. No seed, demonstration or policy route is an input."""
import numpy as np
from action_bridge import Target,compile_targets
from drawer_tools import give_targets,place_from_centers,may_open
from nested import thin

def observe(task,state,xyz,bits):
    cabinet=[l.entity for l in task.cabinet.actor.get_links()]
    blocked=False
    for c in task.scene.get_contacts():
        if not c.points:continue
        x,y=(b.entity for b in c.bodies)
        if y in cabinet:x,y=y,x
        if x in cabinet and (y.name=='left_camera' or y.name.startswith('fl_link')):
            blocked=True
            break
    robot=task.robot
    return dict(left=np.array(state['left_tcp_pose']),right=np.array(state['right_tcp_pose']),
        L=np.array(robot.get_left_arm_real_jointState()[:6]),R=np.array(robot.get_right_arm_real_jointState()[:6]),
        xyz=np.array(xyz),grip=[state['left_gripper'],state['right_gripper']],
        contacts=bits,q=np.array(state['qpos_target14'],float),blocked=blocked)

class Placement:
    """Dense geometry, plus a replaceable view of the SAME proposal for GAR."""
    def __init__(self,obs,origin,fk,solve):
        rule,targets=give_targets(obs,origin)
        if rule not in ('place','release'):raise ValueError(rule)
        self.rule=rule
        self.fk,self.solve=fk,solve
        v,m=compile_targets(place_from_centers(targets,obs,fk),dict(left=obs['L'],right=obs['R']),solve,fk)
        self.knots=[(0,obs['L'])]+[(i+1,v[i,:6])for i in range(len(m))if m[i,0]]
        self.q=obs['q'].copy()
        self.i=0
        self.history=[]
        self.revision=self.open=None
        self.reason=None
        self.ramp=10 if rule=='release' else 14

    def replan(self,obs,times,waypoints,reason):
        targets=[Target('left',dt,tuple(w))for dt,w in zip(times,waypoints)]
        q=obs['L']
        knots=[(self.i,q)]
        for g in place_from_centers(targets,obs,self.fk):
            q=self.solve('left',g.pose,q)
            if np.linalg.norm(self.fk('left',q)[:3]-g.pose[:3])>=.001:
                raise ValueError("unreachable detour")
            knots.append((self.i+g.step,q))
        self.knots=knots
        self.revision=self.i+1
        self.reason=reason

    def check(self,obs):
        """Observe after i executed steps, then decide the next command."""
        obj,drawer=obs['xyz']
        d=obj-drawer
        now=obs['left']
        if self.open is None and may_open(obs):
            self.open=self.i+1
        if (self.open is None and self.revision is None and len(self.knots)>2
                and obs['blocked'] and obs['contacts'][0,0]==3):
            # First test after five steps of lateral travel.
            if self.i==15 and d[0]<-.10 and abs(d[0]-self.history[-5][0])<.015:
                front=now.copy()
                front[1]-=d[1]+.18
                front[2]+=max(0.,.20-d[2])
                dest=now.copy()
                dest[:3]+=drawer-obj+[0.,0.,.085]
                cross=front.copy()
                cross[0]=dest[0]
                over=dest.copy()
                over[2]=front[2]
                self.replan(obs,[10,26,36,46],[front,cross,over,dest],'side')
            elif (self.i>=self.knots[-1][0]+3 and abs(obj[2]-self.history[-3][1])<.003
                  and np.max(np.abs(d[:2]))<.025 and d[2]>=.12):
                front=now.copy()
                front[1]-=.055
                drop=now.copy()
                drop[:3]+=drawer-obj+[0.,-.033,.085]
                dest=drop.copy()
                dest[1]+=.033
                self.replan(obs,[6,15,21],[front,drop,dest],'down')
        self.history.append((float(d[0]),float(obj[2])))

    def draft(self,h=50):
        """Open-loop command proposal at this instant. The next observation can supersede it."""
        t=np.arange(self.i+1,self.i+h+1)
        arr=np.tile(self.q,(h,1))
        if self.open is None:
            steps,values=zip(*self.knots)
            arr[:,:6]=np.stack([np.interp(t,steps,col)for col in zip(*values)],axis=1)
            arr[:,6]=0.
        else:
            arr[:,6]=np.minimum(1.,(t-self.open+1)/self.ramp)
        return arr

    def guide(self,budgets,h=50):
        """Explicit branch for feeding the model. Right arm may also be left unspecified."""
        end=min(h,max(1,self.knots[-1][0]-self.i))
        jaw=min(h,max(1,self.open+self.ramp-1-self.i)) if self.open is not None else h
        return thin(self.q,self.draft(h),budgets,(end,h,jaw,h))

    def step(self,obs):
        self.check(obs)
        self.q=self.draft(1)[0]
        self.i+=1
        return self.q.copy()
