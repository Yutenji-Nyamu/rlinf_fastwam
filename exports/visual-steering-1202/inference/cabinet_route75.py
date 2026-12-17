"""Keep CPU lookahead outside the render process. It receives only executed history + one plan."""
import sys, os, tempfile, subprocess, json
from pathlib import Path
import numpy as np
from cabinet_recenter_slots import RecenterSlots, carrying
from cabinet_judge75 import placement

def preview(mode,seed,tape,xyz):
    script=Path(__file__).resolve().parents[1]/'ops'/'cabinet_preview75.py'
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','NVIDIA_VISIBLE_DEVICES':'none',
         'VK_ICD_FILENAMES':'/dev/null','VK_DRIVER_FILES':'/dev/null'}
    # This child builds only PhysxCpuSystem. Pair the CPU-only device mask
    # with its own module path, independent of the renderer bootstrap.
    base=script.parents[1]
    env['PYTHONPATH']=os.pathsep.join(str(base/name) for name in ('rpent','ops','inference','training'))
    env.pop('LD_PRELOAD',None)
    env.pop('RLINF_OPENDW_GPU_SCOPE_MANIFEST',None)
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'actions.npy'
        out=p.with_suffix('.json')
        np.save(p,tape)
        result=subprocess.run([sys.executable,'-B',str(script),mode,str(seed),str(p),str(out)],
                              env=env,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        if result.returncode:raise RuntimeError(result.stderr[-500:].decode(errors='replace'))
        rec=json.loads(out.read_bytes())
        if abs(xyz-np.asarray(rec['entry'])).max()>1e-5:raise ValueError("Preview prefix mismatch")
        return rec['alert']

class Drawer75(RecenterSlots):
    def __init__(self,task,seed,mode):
        super().__init__(task)
        self.seed=seed
        self.mode=mode
        self.prevent=False
        self.tape=[]
        self.alarm=None
        self.checks=[]

    def keys(self):
        if self.prevent and self.active:return ['prevent','task']
        return super().keys()

    def plan(self,start,xyz,state,actions):
        self.alarm=None
        if self.center or self.active:return False
        kind=None
        if self.mode in ('prevent','joint') and start in (0,50) and not self.decided:
            kind='push'
        elif self.mode in ('placement','joint') and self.contacts and self.contacts[-1][0]==3 and state['left_gripper']<.5:
            if carrying(self.initial[1][1]-xyz[1,1],xyz[0,2]-self.initial[0][2]):kind='carry'
        if kind:
            assert len(self.tape)==start
            from cabinet_cache76 import lookup
            tape=np.vstack((np.array(self.tape).reshape(-1,14),actions))
            saved=lookup(kind,self.seed,tape,xyz)
            self.alarm=preview(kind,self.seed,tape,xyz) if saved is None else saved['alert']
            self.checks.append(dict(start=start,kind=kind,alert=self.alarm,cached=saved is not None))
            if self.alarm and self.alarm==['release',start] and state['left_gripper']>.02:
                self.center=True
                self.events.append(dict(step=start,kind='release',boundary=True))
                return True
        return False

    def after(self,step,xyz,state,action,remaining):
        self.tape.append(action.copy())
        bits=self.read_contacts()
        self.contacts.append([int(bits[0,0]),int(bits[1,1])])
        both=bool(bits[0,0]==3)
        if self.center:return False
        if self.alarm==['prevent',step]:
            self.decided=self.active=self.prevent=True
            self.events.append(dict(step=step,kind='prevent'))
            return True
        if self.observe(step,xyz[0],xyz[1],state['left_tcp_pose'][:3],state['left_gripper'],both):
            if self.prevent and not self.active:self.done[-1]='prevent'
            return True
        if self.active or self.mode not in ('placement','joint'):return False
        event=placement(xyz[0],xyz[1],state['left_tcp_pose'][:3],self.initial,state['left_gripper'],both,remaining)
        if self.alarm==['carry',step] and both:event='carry'
        if event=='release' and not (self.alarm and self.alarm[0]=='release'):return False
        if not event:return False
        self.events.append(dict(step=step,kind=event))
        self.center=True
        return True
