"""Independent drawer candidate. Leave the published scheduler and its cache untouched."""
from pathlib import Path
import json, os, sys, subprocess, tempfile
import numpy as np
from cabinet_preview75 import push_cut


def classify(xyz, left_bits, aperture, start=0):
    """The preview contains only prior commands and this chunk. Row 0 precedes the first action."""
    old=push_cut(xyz,start)
    if old is not None:
        return int(old),'fall'
    if start!=0:
        return None,None
    delta=xyz-xyz[0]
    moved=np.flatnonzero(np.linalg.norm(delta[:,:2],axis=1)>=.06)
    if moved.size:
        i=int(moved[0])
        before=slice(max(0,i-4),i-1)
        if i>=5 and np.max(delta[:i,2])<=.05 and np.any((np.asarray(left_bits)[before]==3)&(np.asarray(aperture)[before]>.8)):
            return i-4,'sweep'
    return None,None


def forecast(sim,seed,tape):
    ep=sim['restore'](seed)
    task=ep.task
    probe=sim['touched'](task,[task.object,task.cabinet])
    points=sim['points']
    xyz=[points(task).copy()]
    left=[]
    jaws=[]
    for cmd in tape:
        task.take_action(cmd.astype(np.float64),action_type='qpos')
        xyz.append(points(task).copy())
        left.append(int(probe()[0,0]))
        jaws.append(float(ep.env._robot_state(ep.sub)['left_gripper']))
        if task.eval_success:break
    xyz=np.asarray(xyz)
    start=len(tape)-50
    cut,risk=classify(xyz[:,0],left,jaws,start)
    return dict(entry=xyz[start].tolist(),cut=cut,risk=risk)


def pull_alert(start_y,had_open,xyz,state,bits,closed_y):
    """Keep the object held. Do not treat a reclosed drawer as an initial missed pull."""
    if closed_y is None or had_open or bits[0]!=3:return False
    return bool(state['left_gripper']<.5 and state['right_gripper']<.5 and
                start_y-xyz[1,1]<.025 and closed_y-state['right_tcp_pose'][1]>.05)


def retreat(tape):
    """Keep both apertures and the right arm stationary while retracing left arm targets."""
    if len(tape)<17:raise ValueError('Requires 17 executed commands')
    result=np.tile(tape[-1],(16,1))
    result[:,:6]=np.asarray(tape[-17:-1])[::-1,:6]
    return result


def need_brake(risk,left_bits):
    return risk=='sweep' or (risk=='fall' and left_bits==3)

from cabinet_route75 import Drawer75
from cabinet_slots import Drawer, OPEN_TRAVEL_M


def isolated(seed,tape):
    """Mirror the existing preview worker; keep PhysX-only execution outside a rendering process."""
    script=Path(__file__).resolve()
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',NVIDIA_VISIBLE_DEVICES='none',
             VK_ICD_FILENAMES='/dev/null',VK_DRIVER_FILES='/dev/null')
    env['PYTHONPATH']=os.pathsep.join(str(script.parents[1]/x)for x in ('rpent','ops','inference','training'))
    for key in ('LD_PRELOAD','RLINF_OPENDW_GPU_SCOPE_MANIFEST'):
        env.pop(key,None)
    with tempfile.TemporaryDirectory()as d:
        p=Path(d)/'commands.npy'
        np.save(p,tape)
        subprocess.run([sys.executable,'-B',str(script),str(seed),str(p)],env=env,check=True,stdout=subprocess.DEVNULL)
        return json.loads(p.with_suffix('.json').read_bytes())


class Drawer112(Drawer75):
    """Opt-in joint candidate; no seed-indexed policy. Original route names except for reopen."""
    def __init__(self,task,seed,mode='joint',predict=isolated):
        super().__init__(task,seed,mode)
        self.predict=predict
        self.risk=None
        self.brake=None
        self.closed_y=None
        self.had_open=False
        self.right=None
        self.retried=False
        self.spans=[]
        self.pending=None

    def keys(self):
        if self.right is not None:return ['reopen','task']
        return super().keys()

    def plan(self,start,xyz,state,actions):
        self.risk=None
        self.alarm=None
        if self.brake is not None:
            # Compatibility with the old 50-row action API. End this chunk after the fixed retreat.
            assert start==self.brake['start']
            actions[:len(self.brake['cmd'])]=self.brake['cmd']
            return False
        if self.right is not None:return False
        if (start in (0,50) and self.mode in ('prevent','joint') and
                not self.center and not self.active and not self.decided):
            assert start==len(self.tape)
            tape=np.vstack((np.asarray(self.tape).reshape(-1,14),actions))
            pred=self.predict(self.seed,tape)
            if np.max(abs(np.asarray(pred['entry'])-xyz))>1e-5:raise ValueError('Preview entry mismatch')
            self.risk=pred['risk']
            self.alarm=['prevent',pred['cut']] if self.risk else None
            self.checks.append(dict(kind='push',start=start,alert=self.alarm,risk=self.risk))
            return False
        return super().plan(start,xyz,state,actions)

    def finish(self,step):
        self.spans.append(dict(**self.pending,stop=int(step)))
        self.pending=None

    def after(self,step,xyz,state,action,remaining):
        # The camera and the actions of a future chunk never enter this detector.
        if state['right_gripper']<.1 and self.closed_y is None:
            self.closed_y=float(state['right_tcp_pose'][1])
        y=self.initial[1][1]
        self.had_open=self.had_open or bool(y-xyz[1,1]>=OPEN_TRAVEL_M)
        if self.right is not None or self.brake is not None:
            self.tape.append(action.copy())
            m=self.read_contacts()
            bits=[int(m[0,0]),int(m[1,1])]
            self.contacts.append(bits)
            if self.brake is not None:
                if step<self.brake['start']+len(self.brake['cmd']):return False
                self.brake=None
                self.events.append(dict(step=step,kind='fresh_observation'))
                self.pending['start']=int(step)
                return True
            self.right.advance(step,state['left_gripper'],state['right_gripper'],
                state['left_tcp_pose'][:3],state['right_tcp_pose'][:3],obj=xyz[0],
                travel=y-xyz[1,1],contacts=bits)
            if self.right.active=='open':return False
            ok=self.right.active=='place'
            self.right=None
            if ok:
                self.done.append('reopen')
                self.finish(step)
            else:
                self.pending=None
            self.events.append(dict(step=step,kind='reopened' if ok else 'lost_object'))
            return True
        switched=super().after(step,xyz,state,action,remaining)
        if switched and self.events[-1]['kind']=='prevent':
            self.pending=dict(prompt='prevent',entry=int(step),start=int(step))
            if need_brake(self.risk,self.contacts[-1][0]):
                self.brake=dict(start=int(step),cmd=retreat(self.tape))
                self.events[-1].update(reason=self.risk,retreat=16)
            return True
        if switched and self.pending and self.events[-1]['kind']=='lifted':
            self.finish(step)
        if (not switched and self.mode=='joint' and not self.retried and not self.active
                and not self.center and pull_alert(y,self.had_open,xyz,state,self.contacts[-1],self.closed_y)):
            self.right=Drawer('left')
            self.right.transition(step,'open','retry_pull')
            self.retried=self.decided=True
            self.pending=dict(prompt='reopen',entry=int(step),start=int(step))
            self.events.append(dict(step=step,kind='retry_pull'))
            return True
        return switched


if __name__=='__main__':
    from cabinet_preview75 import api
    p=Path(sys.argv[2])
    out=forecast(api(),int(sys.argv[1]),np.load(p))
    p.with_suffix('.json').write_text(json.dumps(out))
    os._exit(0)
