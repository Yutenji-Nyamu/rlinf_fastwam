"""Shared RoboTwin episode/trace. The agent API receives calibrated RGB and joints."""
from pathlib import Path
import json,time
import numpy as np
import rtcase as rt
from arm183 import Chain
from command183 import measured,pear_values,fast_call,pear_call,pear_dict,parse_delta,parse_code

def encode(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,Path):return str(x)
    raise TypeError(type(x))
def save(f,x):
    tmp=f.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,default=encode,indent=2,allow_nan=False))
    tmp.replace(f)
def actual_arms(robot):
    from variant182 import Arm
    raw={}
    for i,s in enumerate(rt.SIDES):
        arm=Arm(robot,s)
        for k in ('q0','anchors','axes','lo','hi','tip'):raw[f'{i}_{k}']=getattr(arm,k)
    return [Chain(raw,i)for i in range(2)]
class Episode:
    def __init__(self,b,seed,data,out,live=False,record_all=False):
        self.out=Path(out)
        self.out.mkdir(parents=True,exist_ok=False)
        self.seed=seed
        self.live=live;self.record_all=record_all
        self.t0=time.time()
        self.row=b['by_seed'][str(seed)]
        self.overlap=seed in b['training_scene_overlap']
        self.text=self.row['text']
        self.ep=rt.reset(b,seed) if live else rt.cpu_scene(b,seed)
        self.t=self.ep.task
        self.t.actor_pose=True
        self.arms=actual_arms(self.t.robot)
        np.savez(self.out/'kinematics.npz',
            **{str(i)+'_'+k:getattr(ch,k)for i,ch in enumerate(self.arms)
               for k in ('q0','anchors','axes','lo','hi','tip')})
        self.actions=[]
        self.trace=[rt.report(self.t,self.ep)]
        self.q=self.trace[0][:14].reshape(2,7).astype(float)
        self.rgb=[rt.view(self.t) if live else np.load(data/'inputs'/(str(seed)+'.npz'))['rgb']]
        self.seen=[0];self.history=[]
        self.step_lim=min(700,self.t.step_lim)
        np.savez_compressed(self.out/'reset.npz',rgb=self.rgb[0],tcp=self.tcp(),text=self.text)
    def tcp(self):
        return np.column_stack((rt.state(self.t)[1],self.t.robot.get_normal_real_gripper_val()))
    def pads(self):
        # The RT2 gripper convenience function reads a drive target. Use both
        # actual finger joints for RUA gap feedback, especially during a grasp.
        pads=[]
        for side,tcp in zip(rt.SIDES,rt.state(self.t)[1]):
            entity=getattr(self.t.robot,side+'_entity')
            actual={joint.name:z for joint,z in zip(entity.get_active_joints(),entity.get_qpos())}
            joints=getattr(self.t.robot,side+'_gripper')
            width=sum(float(actual[j[0].name])for j in joints[:2])
            pads.append(measured(tcp,float(np.clip((width+.02)/.11,0,1))))
        return pads
    def frame(self):
        k=len(self.actions)
        if self.live and self.seen[-1]!=k:
            self.rgb.append(rt.view(self.t));self.seen.append(k)
        return self.rgb[-1]
    def stopped(self):
        return self.t.eval_success or len(self.actions)>=self.step_lim or not self.t.actor_pose
    def execute(self,tape):
        a=np.asarray(tape,dtype=float)
        if a.ndim!=2 or a.shape[1]!=14 or not np.isfinite(a).all():raise ValueError('invalid action sequence')
        if max(abs(a.ravel()))>10:raise ValueError('joint limit')
        for u in a:
            if self.stopped():break
            self.t.take_action(u.copy(),action_type='qpos')
            self.q=u.reshape(2,7).copy();self.actions.append(u.copy())
            self.trace.append(rt.report(self.t,self.ep))
            if self.record_all:self.frame()
    def command(self,op,command,speed=1.):
        if op=='pear':
            state=pear_values(self.pads())
            tape=pear_call(self.arms,self.q,state,command,speed)
        elif op=='fast':
            method,args,kwargs=command
            if method=='look':return self.frame()
            if method=='state':return self.pads()
            if 'speed' in kwargs:raise ValueError('unknown keyword')
            tape=fast_call(self.arms,self.q,method,*args,speed=speed,**kwargs)
        else:raise ValueError(op)
        self.execute(tape)
    def log(self,**row):
        row.update(step=len(self.actions),sec=round(time.time()-self.t0,2))
        self.history.append(row)
        with (self.out/'events.jsonl').open('a') as f:f.write(json.dumps(row,default=encode,allow_nan=False)+'\n')
    def finish(self,**meta):
        ok=bool(self.t.eval_success)
        end=bool(self.t.check_success())
        if self.live:self.frame()
        for _ in range(200):self.t.scene.step()
        stable=bool(self.t.check_success())
        n=len(self.actions)
        assert n==self.t.take_action_cnt
        diag=rt.report(self.t,self.ep)
        np.savez_compressed(self.out/'control.npz',actions=np.asarray(self.actions).reshape(n,14),
             diagnostic=np.stack(self.trace),post=diag)
        np.savez_compressed(self.out/'rgb.npz',rgb=np.stack(self.rgb),index=self.seen)
        result=dict(task=rt.TASK,seed=self.seed,training_overlap=self.overlap,scene_bank=rt.BANK_SHA,
            bank_text=self.text,n=n,frames=len(self.rgb),live_views=self.live,settle=200,success=ok,
            at_end=end,stable=stable,checks=bool(self.t.actor_pose),wall_s=round(time.time()-self.t0,3),**meta)
        save(self.out/'result.json',result)
        print('RESULT',json.dumps(result,default=encode),flush=True)
        return ok and stable
    def close(self):
        rt.released(self.ep)
