"""Per-episode optimizations for the auxiliary CPU simulator only."""
import numpy as np

class PlannerCache:
    def __init__(self):
        self.plans={}
        self.bytes=0
        self.hits=0
        self.calls=0

    def apply(self,task):
        from sim_control110 import install
        from sim_cpu79 import attach
        install(task.robot)
        robot=task.robot
        full=robot._entity_qf
        attach(task,'both',False)
        # Native take_action clears the duplicate-force set after every physics substep.
        # Standalone settling calls scene.step directly, so it must recompute each time.
        reduced=robot._entity_qf
        native=task.take_action
        robot._entity_qf=full
        def action(*a,**kw):
            robot._entity_qf=reduced
            try:return native(*a,**kw)
            finally:robot._entity_qf=full
        task.take_action=action
        for side in ('left','right'):
            solver=getattr(task.robot,side+'_mplib_planner')
            self.wrap(solver,side)

    def wrap(self,solver,side):
        original=solver.TOPP
        def keypart(array):
            a=np.asarray(array)
            return a.shape,a.dtype.str,a.tobytes()
        owner=getattr(original,'__self__',solver)
        if not hasattr(owner,'joint_vel_limits') or not hasattr(owner,'joint_acc_limits'):return
        def run(path,step=.1,verbose=False):
            # Native TOPP only depends on these values. Failed plans follow the original fallback.
            self.calls+=1
            key=(side,type(solver),keypart(owner.joint_vel_limits),keypart(owner.joint_acc_limits),
                 keypart(path),float(step),bool(verbose))
            if key in self.plans:
                self.hits+=1
                return self.plans[key]
            result=original(path,step,verbose=verbose)
            # The qpos controller only reads samples and copies targets into the simulator.
            size=sum(a.nbytes for a in result if isinstance(a,np.ndarray))
            if len(self.plans)<4096 and self.bytes+size<=64*1024*1024:
                self.plans[key]=result
                self.bytes+=size
            return result
        solver.TOPP=run

def patch(src):
    head='        self.sim,self.seed=sim,int(seed)'
    at="        ep=self.sim['restore'](self.seed)"
    assert src.count(head)==src.count(at)==1 and 'PlannerCache' not in src
    return src.replace(head,head+'\n        from fast156 import PlannerCache\n        self.planner156=PlannerCache()').replace(
        at,at+'\n        self.planner156.apply(ep.task)')
